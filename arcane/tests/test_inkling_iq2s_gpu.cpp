// Fast spir64 JIT gates for native Inkling-2-Mini GSQ-RCO-IQ2_S.
// Run with ZE_AFFINITY_MASK=5 ONEAPI_DEVICE_SELECTOR=level_zero:gpu
// ZES_ENABLE_SYSMAN=1 SYCL_CACHE_PERSISTENT=0 (oneAPI 2026.1).
#include "../src/models/inkling2_graph.hpp"
#include "iquant_lut_cache.hpp"
#include "kernel_plan_config.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

// In a standalone spir64 image the device linker sees the graph's optional
// DFlash kernels as well. Express its FP16 DPAS using the SYCL matrix API.
#ifdef __SYCL_DEVICE_ONLY__
SYCL_EXTERNAL inline b70nv_float8 intel_sub_group_f16_f16_matrix_mad_k16(
        b70nv_short8 a, b70nv_int8 b, b70nv_float8 c) {
    return b70::inkling_matrix_detail::multiply<b70nv_short8, b70nv_float8, sycl::half>(a, b, c);
}
#endif

namespace {

constexpr const char* kModel = "/media/steve/extended-ssd/llm-models/canary-bench-p2/Inkling-2-Mini-GSQ-RCO-IQ2_S.gguf";

void put16(std::vector<uint8_t>& raw, size_t at, uint16_t v) {
    raw.at(at) = static_cast<uint8_t>(v);
    raw.at(at + 1) = static_cast<uint8_t>(v >> 8);
}

struct Device {
    sycl::queue q;
    std::vector<void*> owned;
    explicit Device(const sycl::device& dev) : q(dev, sycl::property::queue::in_order{}) {
        if (!q.is_in_order()) throw std::runtime_error("ordered queue required");
    }
    ~Device() {
        q.wait();
        for (auto* p : owned) if (p) sycl::free(p, q);
    }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    template <class T> T* alloc(size_t n) {
        owned.emplace_back(nullptr);
        auto* p = sycl::malloc_device<T>(n, q);
        if (!p) throw std::runtime_error("device allocation failed");
        owned.back() = p;
        return p;
    }
    template <class T> T* upload(const std::vector<T>& host) {
        auto* p = alloc<T>(host.size());
        q.memcpy(p, host.data(), host.size() * sizeof(T));
        q.wait_and_throw();
        return p;
    }
    template <class T> std::vector<T> download(const T* p, size_t n) {
        std::vector<T> host(n);
        q.memcpy(host.data(), p, n * sizeof(T));
        q.wait_and_throw();
        return host;
    }

};

float max_error(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) throw std::runtime_error("comparison size mismatch");
    float e = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (!std::isfinite(a[i]) || !std::isfinite(b[i])) throw std::runtime_error("non-finite GEMM result");
        e = std::max(e, std::fabs(a[i] - b[i]));
    }
    return e;
}

std::vector<uint8_t> make_weights(uint32_t type, size_t rows, int K, uint32_t seed) {
    std::vector<uint8_t> raw(rows * b70::ggml_row_bytes(type, static_cast<uint64_t>(K)));
    std::mt19937 rng(seed);
    const size_t rb = b70::ggml_row_bytes(type, static_cast<uint64_t>(K));
    for (size_t row = 0; row < rows; ++row) {
        uint8_t* r = raw.data() + row * rb;
        for (int b = 0; b < K / static_cast<int>(b70::ggml_block_elems(type)); ++b) {
            uint8_t* blk = r + static_cast<size_t>(b) * b70::ggml_block_bytes(type);
            put16(raw, static_cast<size_t>(blk - raw.data()),
                  static_cast<uint16_t>((row + b + seed) % 11 == 0 ? 0x0001 : 0x1800 + ((row + b) & 7) * 0x40));
            if (type == b70::GGML_Q2_0) {
                for (int j = 0; j < 16; ++j) blk[2 + j] = static_cast<uint8_t>(rng());
            } else if (type == b70::GGML_IQ1_S) {
                for (int j = 0; j < 32; ++j) blk[2 + j] = static_cast<uint8_t>(rng());
                for (int j = 0; j < 8; ++j)
                    put16(raw, static_cast<size_t>(blk - raw.data()) + 34 + 2 * j,
                          static_cast<uint16_t>(rng() ^ ((row + b + j) & 1 ? 0x8000u : 0u)));
            } else {
                throw std::invalid_argument("fixture type");
            }
        }
    }
    return raw;
}

std::vector<float> dequant(uint32_t type, const std::vector<uint8_t>& raw, int K) {
    const size_t rows = raw.size() / b70::ggml_row_bytes(type, static_cast<uint64_t>(K));
    const size_t rb = b70::ggml_row_bytes(type, static_cast<uint64_t>(K));
    std::vector<float> out(rows * static_cast<size_t>(K));
    for (size_t row = 0; row < rows; ++row)
        b70::dequant_row(type, raw.data() + row * rb, out.data() + row * K, K,
                         b70::iquant_detail::iq1s_grid);
    return out;
}

void check_close(const char* label, const std::vector<float>& got, const std::vector<float>& ref, int M) {
    const float err = max_error(got, ref);
    std::printf("[GATE 1] %s M=%d max_abs_err=%.9g\n", label, M, err);
    if (err >= 1.0e-4f) throw std::runtime_error(std::string(label) + " exactness failed");
}

void dense_gate(Device& d, uint32_t type, int N, int K, int M) {
    auto raw = make_weights(type, static_cast<size_t>(N), K, 42 + type + M);
    auto w = dequant(type, raw, K);
    std::vector<float> x(static_cast<size_t>(M) * K), ref(static_cast<size_t>(M) * N);
    std::mt19937 rng(91 + M);
    std::uniform_real_distribution<float> dist(-0.03f, 0.03f);
    for (float& v : x) v = dist(rng);
    x[0] = 0.0f;
    if (x.size() > 1) x[1] = -0.0f;
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k) sum = std::fma(w[static_cast<size_t>(n) * K + k], x[static_cast<size_t>(m) * K + k], sum);
            ref[static_cast<size_t>(m) * N + n] = sum;
        }
    auto* dw = d.upload(raw);
    auto* dx = d.upload(x);
    auto* dy = d.alloc<float>(ref.size());
    if (!b70::try_launch_iquant_gemm(d.q, b70::iquant_detail::device_lut(d.q), type, dw, dx, dy, N, K, M)) throw std::runtime_error("dense dispatch refused");
    auto got = d.download(dy, ref.size());
    check_close(b70::ggml_type_name(type), got, ref, M);
}

void moe_gate(Device& d, int M) {
    constexpr uint32_t type = b70::GGML_IQ1_S;
    constexpr int K = 256, FF = 64, E = 2, TOP = 2;
    const int pairs = M * TOP;
    auto raw = make_weights(type, static_cast<size_t>(E) * 2 * FF, K, 101 + M);
    auto w = dequant(type, raw, K);
    std::vector<float> x(static_cast<size_t>(M) * K), ref(static_cast<size_t>(pairs) * FF);
    std::vector<int32_t> ids(pairs);
    std::mt19937 rng(211 + M);
    std::uniform_real_distribution<float> dist(-0.02f, 0.02f);
    for (float& v : x) v = dist(rng);
    for (int s = 0; s < pairs; ++s) ids[s] = s % E;
    for (int s = 0; s < pairs; ++s) {
        const int m = s / TOP, e = ids[s];
        for (int ff = 0; ff < FF; ++ff) {
            float g = 0.0f, u = 0.0f;
            for (int k = 0; k < K; ++k) {
                const float xv = x[static_cast<size_t>(m) * K + k];
                g = std::fma(w[(static_cast<size_t>(e) * 2 * FF + ff) * K + k], xv, g);
                u = std::fma(w[(static_cast<size_t>(e) * 2 * FF + FF + ff) * K + k], xv, u);
            }
            ref[static_cast<size_t>(s) * FF + ff] = g / (1.0f + std::exp(-g)) * u;
        }
    }
    auto* dw = d.upload(raw); auto* dx = d.upload(x); auto* di = d.upload(ids);
    auto* dh = d.alloc<float>(ref.size());
    if (!b70::try_launch_iquant_moe_gate_up_act(d.q, b70::iquant_detail::device_lut(d.q), b70::kernel_plan::iquant_moe_plan(), type, false, dw, nullptr, dx, di, dh, M, TOP, FF, K, 0, E))
        throw std::runtime_error("IQ1_S MoE gate/up dispatch refused");
    auto got = d.download(dh, ref.size());
    check_close("IQ1_S routed gate_up", got, ref, M);
}

void moe_down(Device& d, int M) {
    constexpr uint32_t type = b70::GGML_Q2_0;
    constexpr int FF = 64, N = 16, E = 2, TOP = 2;
    const int pairs = M * TOP;
    auto raw = make_weights(type, static_cast<size_t>(E) * N, FF, 301 + M);
    auto w = dequant(type, raw, FF);
    std::vector<float> h(static_cast<size_t>(pairs) * FF), ref(static_cast<size_t>(M) * N), wts(pairs);
    std::vector<int32_t> ids(pairs);
    std::mt19937 rng(411 + M);
    std::uniform_real_distribution<float> dist(-0.03f, 0.03f);
    for (float& v : h) v = dist(rng);
    for (int s = 0; s < pairs; ++s) { ids[s] = s % E; wts[s] = s % TOP ? 0.25f : 0.75f; }
    for (int m = 0; m < M; ++m)
        for (int n = 0; n < N; ++n) {
            float sum = 0.0f;
            for (int k = 0; k < TOP; ++k) {
                const int s = m * TOP + k, e = ids[s];
                float dot = 0.0f;
                for (int j = 0; j < FF; ++j)
                    dot = std::fma(w[(static_cast<size_t>(e) * N + n) * FF + j], h[static_cast<size_t>(s) * FF + j], dot);
                sum = std::fma(wts[s], dot, sum);
            }
            ref[static_cast<size_t>(m) * N + n] = sum;
        }
    auto* dw = d.upload(raw); auto* dh = d.upload(h); auto* di = d.upload(ids); auto* dwt = d.upload(wts);
    auto* dy = d.alloc<float>(ref.size());
    if (!b70::try_launch_iquant_moe_down_reduce(d.q, b70::iquant_detail::device_lut(d.q), b70::kernel_plan::iquant_moe_plan(), type, dw, dh, di, dwt, dy, M, TOP, N, FF, false, 0, E))
        throw std::runtime_error("Q2_0 MoE down dispatch refused");
    auto got = d.download(dy, ref.size());
    check_close("Q2_0 routed down", got, ref, M);
}

// Compare the actual fused Inkling operator (including SiTU and routing) with
// independent scalar dot products on decoded GGUF weights.
void inkling_moe_gate(Device& d, int m) {
    constexpr int width = 256, ff = 64, top = 8;
    const auto gate_raw = make_weights(b70::GGML_IQ1_S, top * 2 * ff, width, 599);
    const auto down_raw = make_weights(b70::GGML_Q2_0, top * width, ff, 607);
    const auto gate = dequant(b70::GGML_IQ1_S, gate_raw, width);
    const auto down = dequant(b70::GGML_Q2_0, down_raw, ff);
    std::vector<float> x(m * width), gs(top), ds(top), weights(m * top);
    std::vector<int32_t> ids(m * top);
    std::vector<float> hidden(m * top * ff), out(m * width);
    for (size_t i = 0; i < x.size(); ++i) x[i] = float(int(i % 31) - 15) * 0.083f;
    for (int e = 0; e < top; ++e) { gs[e] = (3 + e) * 0.5f; ds[e] = (10 - e) * 0.25f; }
    for (int row = 0; row < m; ++row) {
        for (int k = 0; k < top; ++k) {
            const int slot = row * top + k, e = (row + 3 * k) % top;
            ids[slot] = e;
            weights[slot] = float(k + 1) / 36.0f;
            for (int f = 0; f < ff; ++f) {
                const size_t off = (e * 2 * ff + f) * width;
                float g = 0, u = 0;
                for (int j = 0; j < width; ++j) {
                    g = std::fma(gate[off + j], x[row * width + j], g);
                    u = std::fma(gate[off + ff * width + j], x[row * width + j], u);
                }
                if (m > 1) { g *= gs[e]; u *= gs[e]; }
                hidden[slot * ff + f] = (4.0f * std::tanh(g / 4.0f) / (1.0f + std::exp(-g))) *
                                        (25.0f * std::tanh(u / 25.0f));
            }
            for (int n = 0; n < width; ++n) {
                float v = 0;
                for (int j = 0; j < ff; ++j)
                    v = std::fma(down[(e * width + n) * ff + j], hidden[slot * ff + j], v);
                out[row * width + n] += (m > 1 ? v * ds[e] : v) * weights[slot];
            }
        }
    }
    auto* h = d.alloc<float>(hidden.size());
    auto* y = d.alloc<float>(out.size());
    b70::inkling_ops::general_experts(d.q, d.upload(gate_raw), b70::GGML_IQ1_S,
        d.upload(down_raw), b70::GGML_Q2_0, m > 1 ? d.upload(gs) : nullptr,
        m > 1 ? d.upload(ds) : nullptr, d.upload(x), d.upload(ids), d.upload(weights),
        h, y, m, width, ff, 4.0f, 25.0f);
    check_close("Inkling IQ1_S SiTU", d.download(h, hidden.size()), hidden, m);
    check_close("Inkling Q2_0 weighted down", d.download(y, out.size()), out, m);
}

std::vector<int32_t> generate(b70::Inkling2Graph& graph, const std::vector<int32_t>& prompt,
                              int count, double* decode_seconds = nullptr) {
    if (prompt.empty()) throw std::invalid_argument("empty prompt");
    std::vector<int32_t> out;
    int32_t next = -1;
    for (size_t at = 0; at < prompt.size();) {
        const int n = static_cast<int>(std::min<size_t>(16, prompt.size() - at));
        next = graph.forward_chunk(prompt.data() + at, n, at + n == prompt.size());
        at += static_cast<size_t>(n);
    }
    out.push_back(next);
    const auto t0 = std::chrono::steady_clock::now();
    for (int i = 1; i < count; ++i) {
        next = graph.forward_chunk(&next, 1, true);
        out.push_back(next);
    }
    if (decode_seconds)
        *decode_seconds = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    return out;
}

void live_gates(const sycl::device& dev) {
    const size_t tensors = b70::GGUFFile(kModel).tensors.size();
    if (tensors != 704) throw std::runtime_error("unexpected model tensor count");
    b70::Inkling2Graph graph(kModel, dev, 2048, 16);
    const double gib = static_cast<double>(graph.total_vram_bytes()) / static_cast<double>(size_t(1) << 30);
    std::printf("[GATE 2] loaded %zu-tensor GGUF ctx=2048 VRAM=%.3f GiB\n", tensors, gib);
    if (gib >= 11.0) throw std::runtime_error("12 GB friendliness gate failed");

    auto tok = b70::GGUFTokenizer::from_gguf(kModel);
    const auto prompt = tok.encode_chat_effort({{"user", "What is 17 * 23? Reply with just the number."}}, "none");
    if (prompt.size() < 16) throw std::runtime_error("short tokenizer fixture");
    const std::vector<int32_t> first16(prompt.begin(), prompt.begin() + 16);
    const int chunked = generate(graph, first16, 1).front();
    graph.reset();
    int serial = -1;
    for (size_t i = 0; i < first16.size(); ++i) serial = graph.forward_chunk(&first16[i], 1, i + 1 == first16.size());
    std::printf("[GATE 3] prefill16 next=%d serial next=%d\n", chunked, serial);
    if (chunked != serial) throw std::runtime_error("prefill/serial next-token mismatch");

    graph.reset();
    double seconds = 0.0;
    const auto ids = generate(graph, prompt, 32, &seconds);
    const double rate = seconds > 0.0 ? 31.0 / seconds : 0.0;
    std::printf("[GATE 4] 32-token decode rate=%.3f tok/s\n", rate);

    // Measure exactly 31 decode intervals. Separately finish the chat turn so
    // the correctness check examines the user-visible answer, even if the
    // model emits a thinking part before its text part.
    auto turn = ids;
    const int sampling_end = tok.token_id("<|content_model_end_sampling|>");
    const int text_part = tok.token_id("<|content_text|>");
    const int message_end = tok.token_id("<|end_message|>");
    if (sampling_end < 0 || text_part < 0 || message_end < 0)
        throw std::runtime_error("missing Inkling chat control tokens");
    while (std::find(turn.begin(), turn.end(), sampling_end) == turn.end() && turn.size() < 256) {
        const auto next = graph.forward_chunk(&turn.back(), 1, true);
        turn.push_back(next);
    }
    const auto stop = std::find(turn.begin(), turn.end(), sampling_end);
    if (stop == turn.end()) throw std::runtime_error("arithmetic reply did not finish");
    std::vector<int32_t> answer;
    bool in_text = false;
    for (auto at = turn.begin(); at != stop; ++at) {
        if (*at == text_part) in_text = true;
        else if (*at == message_end) in_text = false;
        else if (in_text) answer.push_back(*at);
    }
    const auto text = tok.decode(answer, true);
    std::printf("[GATE 4] answer: %s\n", text.c_str());

    graph.reset();
    if (ids != generate(graph, prompt, 32)) throw std::runtime_error("reset repeat was not bit-exact");
    std::printf("[GATE 4] reset() 32/32 bit-exact repeat PASS\n");
    const auto first = text.find_first_not_of(" \t\r\n");
    const auto last = text.find_last_not_of(" \t\r\n");
    if (first == std::string::npos || text.substr(first, last - first + 1) != "391")
        throw std::runtime_error("arithmetic reply differs from 391");
}

} // namespace

int main(int argc, char** argv) {
    try {
        const auto gpus = b70::enumerate_intel_gpus();
        if (gpus.size() != 1) throw std::runtime_error("select one Intel GPU with ZE_AFFINITY_MASK=5");
        Device d(gpus.front());
        std::printf("device: %s\n", d.q.get_device().get_info<sycl::info::device::name>().c_str());
        for (int M : {1, 16}) {
            dense_gate(d, b70::GGML_Q2_0, 8, 64, M);
            dense_gate(d, b70::GGML_IQ1_S, 8, 256, M);
            moe_gate(d, M);
            moe_down(d, M);
            inkling_moe_gate(d, M);
        }
        std::printf("[GATE 1] Q2_0 + IQ1_S dense GEMM and routed MoE PASS\n");
        if (argc > 1 && std::string_view(argv[1]) == "--kernels-only") return 0;
        live_gates(gpus.front());
        std::printf("ALL INKLING IQ2_S GPU GATES PASSED!\n");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
