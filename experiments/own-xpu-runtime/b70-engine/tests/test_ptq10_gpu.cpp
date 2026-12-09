// Standalone Prism PTQ1_0 Card-5 JIT verification. No AOT; run with ZE_AFFINITY_MASK=5.
#include "../src/models/qwen35_graph.hpp"
#include "../../shared/tokenizer.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr const char* kModel = "/media/steve/extended-ssd/llm-models/canary-bench-p2/Ternary-Bonsai-2.5-27B-PTQ1_0-mtp.gguf";
using Clock = std::chrono::steady_clock;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

double seconds(Clock::time_point begin) {
    return std::chrono::duration<double>(Clock::now() - begin).count();
}

float max_abs_error(const std::vector<float>& a, const std::vector<float>& b) {
    require(a.size() == b.size(), "comparison size mismatch");
    float error = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        require(std::isfinite(a[i]) && std::isfinite(b[i]), "non-finite comparison at " + std::to_string(i));
        error = std::max(error, std::fabs(a[i] - b[i]));
    }
    return error;
}

void gate_packed_trits() {
    std::array<uint8_t, 28> block{};
    std::array<float, 128> expected{};
    for (const uint16_t scale : {0x0000, 0x8000, 0x0001, 0x8001, 0x3555, 0xbc00, 0x7bff}) {
        block[26] = static_cast<uint8_t>(scale);
        block[27] = static_cast<uint8_t>(scale >> 8);
        for (unsigned value = 0; value < 256; ++value) {
            for (unsigned byte = 0; byte < 26; ++byte)
                block[byte] = static_cast<uint8_t>(value + byte);
            b70::dequant_row(b70::GGML_PTQ1_0, block.data(), expected.data(), 128);
            for (int j = 0; j < 128; ++j) {
                const auto [byte, digit] = b70::ptq10::trit_position(j);
                const int packed = b70::ptq10::trit5_lut[block[byte]];
                const int trit = ((packed >> (2 * digit)) & 3) - 1;
                const float decoded = static_cast<float>(trit) * b70::ptq10::block_scale<true>(block.data());
                if (trit != b70::ptq10::trit_at(block.data(), j) ||
                    std::bit_cast<uint32_t>(decoded) != std::bit_cast<uint32_t>(expected[j]))
                    throw std::runtime_error("PTQ packed trit mismatch at byte value " +
                                             std::to_string(block[byte]) + ", feature " + std::to_string(j));
            }
        }
    }
}

void gate1_codec(uint32_t type) {
    constexpr int N = 33, K = 256, M = 17, V = 4, E = 4;
    std::mt19937 rng(29077);
    const bool ptq = type == b70::GGML_PTQ1_0;
    const char* label = ptq ? "PTQ" : "PQ2";
    const size_t bytes = b70::ggml_row_bytes(type, 128);
    std::vector<uint8_t> weights(static_cast<size_t>(N) * (K / 128) * bytes);
    for (auto& v : weights) v = static_cast<uint8_t>(rng());
    auto put_scale = [&](int row, int block, uint16_t value) {
        const size_t off = (static_cast<size_t>(row) * (K / 128) + block) * bytes + (ptq ? 26u : 0u);
        weights[off] = static_cast<uint8_t>(value);
        weights[off + 1] = static_cast<uint8_t>(value >> 8);
    };
    for (int n = 0; n < N; ++n) for (int b = 0; b < K / 128; ++b) put_scale(n, b, 0x3800 + n * 0x40 + b * 0x20);
    std::vector<float> x(static_cast<size_t>(M) * K), dequant(static_cast<size_t>(N) * K);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    for (auto& v : x) v = dist(rng);
    for (int n = 0; n < N; ++n)
        b70::dequant_row(type, weights.data() + static_cast<size_t>(n) * (K / 128) * bytes,
                         dequant.data() + static_cast<size_t>(n) * K, K);

    b70::DeviceContext dev(b70::enumerate_intel_gpus().at(0), 0);
    require(dev.q.is_in_order(), "test queue is not in order");
    auto* dw = dev.alloc_dev<uint8_t>(weights.size());
    auto* dx = dev.alloc_dev<float>(x.size());
    const size_t output_count = static_cast<size_t>(N) * M + 32; // tail overwrite canary
    auto* dy = dev.alloc_dev<float>(output_count);
    dev.q.memcpy(dw, weights.data(), weights.size());
    dev.q.memcpy(dx, x.data(), x.size() * sizeof(float));
    dev.q.wait_and_throw();
    std::vector<float> actual(output_count), expected(output_count);
    if (ptq) {
        for (const int invalid_k : {127, 129}) {
            bool rejected = false;
            try {
                b70::ptq10::launch_gemm(dev.q, dw, dx, dy, N, invalid_k, 1);
            } catch (const std::invalid_argument&) {
                rejected = true;
            }
            require(rejected, "PTQ accepted an incomplete block");
        }
    }
    for (const int m : {1, 5, 16, M}) {
        std::fill(expected.begin(), expected.end(), 12345.0f);
        dev.q.memcpy(dy, expected.data(), expected.size() * sizeof(float));
        dev.q.wait_and_throw();
        b70::ptq10::launch_gemm(dev.q, dw, dx, dy, N, K, m, nullptr, false, type);
        dev.q.memcpy(actual.data(), dy, actual.size() * sizeof(float));
        dev.q.wait_and_throw();
        for (int token = 0; token < m; ++token) for (int n = 0; n < N; ++n) {
            float sum = 0.0f;
            for (int k = 0; k < K; ++k)
                sum += dequant[static_cast<size_t>(n) * K + k] * x[static_cast<size_t>(token) * K + k];
            expected[static_cast<size_t>(token) * N + n] = sum;
        }
        if (ptq) {
            // The pre-Track-B dot product is the bit-exact projection oracle.
            b70::ptq10::PtqGemmKernel<true> reference{dw, dx, dy, nullptr, N, K, m, false};
            dev.q.parallel_for(b70::ptq10::subgroup_range(static_cast<size_t>(N) * m), reference);
            std::vector<float> previous(static_cast<size_t>(N) * m);
            dev.q.memcpy(previous.data(), dy, previous.size() * sizeof(float));
            dev.q.wait_and_throw();
            for (size_t i = 0; i < previous.size(); ++i)
                if (std::bit_cast<uint32_t>(actual[i]) != std::bit_cast<uint32_t>(previous[i]))
                    throw std::runtime_error("PTQ projection changed at M=" + std::to_string(m) +
                                             ", output " + std::to_string(i));
        }
        const float error = max_abs_error(actual, expected);
        require(error < 1.0e-5f, std::string(label) + " M=" + std::to_string(m) + " GPU GEMM error " + std::to_string(error));
        std::cout << "GATE1 " << label << "_GEMM M=" << m << " PASS max_abs_err=" << error << "\n";
    }

    auto* dt = dev.alloc_dev<int32_t>(E);
    auto* de = dev.alloc_dev<float>(static_cast<size_t>(E) * K);
    const std::vector<int32_t> ids{2, 0, 3, 1};
    dev.q.memcpy(dt, ids.data(), ids.size() * sizeof(int32_t));
    dev.q.wait_and_throw();
    b70::ptq10::launch_embed_lookup(dev.q, dw, dt, de, E, K, V, type);
    actual.resize(static_cast<size_t>(E) * K);
    dev.q.memcpy(actual.data(), de, actual.size() * sizeof(float));
    dev.q.wait_and_throw();
    expected.resize(actual.size());
    for (int e = 0; e < E; ++e) for (int k = 0; k < K; ++k)
        expected[static_cast<size_t>(e) * K + k] = dequant[static_cast<size_t>(ids[e]) * K + k];
    const float error = max_abs_error(actual, expected);
    require(error < 1.0e-5f, std::string(label) + " embedding lookup mismatch");
    std::cout << (ptq ? "GATE1 EMBED_LOOKUP" : "GATE1 PQ2_EMBED_LOOKUP") << " PASS max_abs_err=" << error << "\n";
}

void gate1_fwht() {
    b70::DeviceContext dev(b70::enumerate_intel_gpus().at(0), 0);
    std::mt19937 rng(29077);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    for (const int width : {1024, 5120, 6144, 17408}) {
        const int rows = 2;
        std::vector<float> input(static_cast<size_t>(rows) * width), signs(width), roundtrip(input.size());
        for (auto& v : input) v = dist(rng);
        for (auto& v : signs) v = (rng() & 1u) ? 1.0f : -1.0f;
        auto* fi = dev.alloc_dev<float>(input.size());
        auto* fs = dev.alloc_dev<float>(signs.size());
        auto* fo = dev.alloc_dev<float>(input.size());
        dev.q.memcpy(fi, input.data(), input.size() * sizeof(float));
        dev.q.memcpy(fs, signs.data(), signs.size() * sizeof(float));
        dev.q.wait_and_throw();
        const bool grouped = width == 6144;
        b70::ptq10::launch_fwht(dev.q, fi, fs, fo, rows, width, false, grouped ? 128 : 0, grouped ? 16 : 0, grouped ? 3 : 0);
        std::vector<float> forward(input.size());
        dev.q.memcpy(forward.data(), fo, forward.size() * sizeof(float));
        dev.q.wait_and_throw();
        b70::ptq10::launch_fwht(dev.q, fo, fs, fi, rows, width, true);
        dev.q.memcpy(roundtrip.data(), fi, roundtrip.size() * sizeof(float));
        dev.q.wait_and_throw();

        // GGML ne[0] is contiguous. Transpose whole 128-value heads before the rotation.
        std::vector<float> expected_roundtrip(input);
        if (grouped) {
            for (int row = 0; row < rows; ++row)
                for (int k = 0; k < 16; ++k)
                    for (int rep = 0; rep < 3; ++rep)
                        std::copy_n(input.data() + row * width + (rep * 16 + k) * 128, 128,
                                    expected_roundtrip.data() + row * width + (k * 3 + rep) * 128);
        }
        // Compare the forward result independently. Opposite mistakes can cancel in a round trip.
        std::vector<float> expected_forward(input.size());
        for (int row = 0; row < rows; ++row) {
            for (int block = 0; block < width; block += 1024) {
                for (unsigned i = 0; i < 1024; ++i) {
                    double sum = 0;
                    for (unsigned j = 0; j < 1024; ++j) {
                        const float x = expected_roundtrip[row * width + block + j] * signs[block + j];
                        sum += (std::popcount(i & j) & 1) ? -x : x;
                    }
                    expected_forward[row * width + block + i] = static_cast<float>(sum / 32.0);
                }
            }
        }
        require(max_abs_error(forward, expected_forward) < 1.0e-5f, "Prism forward matrix mismatch at " + std::to_string(width));
        const float error = max_abs_error(roundtrip, expected_roundtrip);
        require(error < 1.0e-5f, "Prism FWHT round-trip mismatch at width " + std::to_string(width) +
                                 ": " + std::to_string(error));
        std::cout << "GATE1 FWHT_ROUNDTRIP width=" << width << (grouped ? " grouped" : "")
                  << " PASS max_abs_err=" << error << "\n";
    }
}

void cold_dram_benchmark(b70::DeviceContext& dev, int N, int K, int M) {
    constexpr int copies = 8, rounds = 16;
    const size_t weight_bytes = static_cast<size_t>(N) * (K / 128) * 28u;
    std::mt19937 rng(static_cast<unsigned>(N ^ K ^ M));
    std::vector<uint8_t> weights(weight_bytes);
    for (auto& v : weights) v = static_cast<uint8_t>(rng());
    for (size_t off = 26; off < weights.size(); off += 28) {
        weights[off] = 0;
        weights[off + 1] = 0x38;
    }
    std::vector<float> x(static_cast<size_t>(M) * K);
    std::uniform_real_distribution<float> dist(-0.25f, 0.25f);
    for (auto& v : x) v = dist(rng);

    // Eight alternating copies exceed L2 even for the smallest real shape.
    std::vector<uint8_t*> dw;
    dw.reserve(copies);
    for (int i = 0; i < copies; ++i) {
        auto* p = dev.alloc_dev<uint8_t>(weight_bytes);
        dev.q.memcpy(p, weights.data(), weight_bytes);
        dev.q.wait_and_throw();
        dw.push_back(p);
    }
    auto* dx = dev.alloc_dev<float>(x.size());
    auto* dy = dev.alloc_dev<float>(static_cast<size_t>(M) * N);
    dev.q.memcpy(dx, x.data(), x.size() * sizeof(float));
    dev.q.wait_and_throw();
    for (auto* w : dw)
        b70::ptq10::launch_gemm(dev.q, w, dx, dy, N, K, M);
    dev.q.wait_and_throw();

    std::vector<double> times;
    times.reserve(rounds);
    for (int i = 0; i < rounds; ++i) {
        const auto begin = Clock::now();
        b70::ptq10::launch_gemm(dev.q, dw[i % copies], dx, dy, N, K, M);
        dev.q.wait_and_throw();
        times.push_back(seconds(begin));
    }
    std::sort(times.begin(), times.end());
    const double elapsed = times[times.size() / 2];
    const double traffic = static_cast<double>(weight_bytes) +
                           static_cast<double>(x.size() + static_cast<size_t>(M) * N) * sizeof(float);
    std::cout << "COLD_DRAM PTQ_GEMM M=" << M << " N=" << N << " K=" << K
              << " us=" << std::fixed << std::setprecision(2) << elapsed * 1.0e6
              << " GB/s=" << traffic / elapsed * 1.0e-9
              << " min_us=" << times.front() * 1.0e6
              << " max_us=" << times.back() * 1.0e6 << "\n";
}

void cold_dram_gates() {
    b70::DeviceContext dev(b70::enumerate_intel_gpus().at(0), 0);
    require(dev.q.is_in_order(), "cold-DRAM test queue is not in order");
    for (const int m : {1, 16}) {
        cold_dram_benchmark(dev, 5120, 5120, m);
        cold_dram_benchmark(dev, 17408, 5120, m);
        cold_dram_benchmark(dev, 5120, 17408, m);
    }
}

struct Generation {
    std::vector<int32_t> ids;
    std::string text;
    double decode_s = 0.0;
    int decode_calls = 0;
};

Generation generate(b70::Qwen35Graph& graph, const b70::GGUFTokenizer& tok,
                    const std::vector<int32_t>& prompt, int max_new, bool stop_at_eos) {
    graph.reset();
    Generation result;
    int32_t next = graph.forward_chunk(prompt.data(), static_cast<int>(prompt.size()), true);
    result.ids.push_back(next);
    const auto stops = tok.default_stop_ids();
    auto is_stop = [&](int32_t id) { return std::find(stops.begin(), stops.end(), id) != stops.end(); };
    const auto begin = Clock::now();
    for (int i = 1; i < max_new && !(stop_at_eos && is_stop(next)); ++i) {
        next = graph.forward_chunk(&next, 1, true);
        result.ids.push_back(next);
        ++result.decode_calls;
    }
    result.decode_s = seconds(begin);
    if (stop_at_eos) {
        require(is_stop(result.ids.back()), "math answer exceeded the output budget before EOS");
        result.text = tok.decode(std::vector<int32_t>(result.ids.begin(), result.ids.end() - 1), false);
    }
    return result;
}

std::string trim(std::string s) {
    const auto first = s.find_first_not_of(" \t\r\n");
    if (first == std::string::npos) return {};
    const auto last = s.find_last_not_of(" \t\r\n");
    return s.substr(first, last - first + 1);
}

void print_ids(const std::vector<int32_t>& ids) {
    std::cout << "[";
    for (size_t i = 0; i < ids.size(); ++i) { if (i) std::cout << ","; std::cout << ids[i]; }
    std::cout << "]";
}

void live_gates() {
    b70::GGUFFile gguf(kModel);
    require(gguf.cfg.arch == "qwen35" && gguf.cfg.n_layers == 65 && gguf.cfg.n_trunk_layers() == 64,
            "unexpected Ternary-Bonsai trunk identity");
    require(gguf.meta_sa.at("prism.hadamard.weight_names").size() == 401 &&
            gguf.meta_ia.at("prism.hadamard.sign_values").size() == 28672,
            "Prism metadata was not retained by the GGUF parser");
    const b70::GGUFTokenizer tok = b70::GGUFTokenizer::from_gguf(kModel);
    b70::Qwen35Graph graph(gguf, {0}, 2048, false);
    const double vram_gib = static_cast<double>(graph.total_vram_bytes()) / (1024.0 * 1024.0 * 1024.0);
    require(graph.total_vram_bytes() < (size_t{15} << 29), "PTQ model exceeded 7.5 GiB VRAM");
    std::cout << "GATE2 LOAD PASS ctx=2048 VRAM_GiB=" << std::fixed << std::setprecision(3) << vram_gib << "\n";

    const std::vector<b70::ChatMessage> messages{{"user", "What is 17 * 23? Reply with just the number."}};
    const std::vector<int32_t> prompt = tok.encode_chat(messages, false);
    require(prompt.size() >= 16, "math prompt has fewer than 16 tokens");
    graph.reset();
    const int32_t batch_next = graph.forward_chunk(prompt.data(), 16, true);
    graph.reset();
    int32_t serial_next = -1;
    for (int i = 0; i < 16; ++i) serial_next = graph.forward_chunk(&prompt[i], 1, i == 15);
    require(serial_next == batch_next, "16-token prefill and serial decode disagree");
    std::cout << "GATE3 PREFILL16_VS_SERIAL PASS next=" << batch_next << "\n";

    const Generation math = generate(graph, tok, prompt, 32, true);
    require(trim(math.text) == "391", "math output is not exactly 391: " + math.text);
    std::cout << "GATE4 MATH PASS text=" << std::quoted(math.text) << " ids=";
    print_ids(math.ids);
    std::cout << "\n";
    const Generation repeated = generate(graph, tok, prompt, 32, true);
    require(repeated.ids == math.ids, "reset did not reproduce math tokens bit-exactly");
    std::cout << "GATE4 RESET PASS bit_exact_tokens=" << math.ids.size() << "\n";

    const Generation speed = generate(graph, tok, prompt, 33, false);
    require(speed.decode_calls == 32 && speed.decode_s > 0.0, "32-token decode timing did not complete");
    std::cout << "GATE4 DECODE_SPEED PASS tokens=32 seconds=" << std::setprecision(6) << speed.decode_s
              << " tok_s=" << std::setprecision(3) << (32.0 / speed.decode_s) << "\n";
}

// Compare a legacy GGUF with the pre-Track-B b70_engine run using the same
// --tokens 1,2,3 --gen 8 --ctx 2048 --mode lossless configuration.
void legacy_replay(const char* model, int count, char** expected) {
    require(count > 0, "legacy replay needs baseline token IDs");
    b70::GGUFFile gguf(model);
    require(!gguf.meta_i.count("prism.hadamard.version"), "expected a non-Prism GGUF");
    b70::Qwen35Graph graph(gguf, {0}, 2048, false);
    const int32_t prompt[] = {1, 2, 3};
    int32_t token = graph.forward_chunk(prompt, 3, true);
    std::vector<int32_t> generated;
    for (int i = 0; i < count; ++i) {
        if (i) token = graph.forward_chunk(&token, 1, true);
        require(token == std::stoi(expected[i]), "legacy token mismatch at " + std::to_string(i));
        generated.push_back(token);
    }
    std::cout << "LEGACY_REPLAY PASS ids=";
    print_ids(generated);
    std::cout << "\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        std::cout << std::unitbuf;
        const char* affinity = std::getenv("ZE_AFFINITY_MASK");
        require(affinity && std::string(affinity) == "5", "run with ZE_AFFINITY_MASK=5");
        if (argc >= 4 && std::string(argv[1]) == "--legacy-replay") {
            legacy_replay(argv[2], argc - 3, argv + 3);
            return 0;
        }
        require(argc == 1, "usage: test_ptq10_gpu [--legacy-replay model baseline_token ...]");
        gate_packed_trits();
        gate1_codec(b70::GGML_PTQ1_0);
        gate1_codec(b70::GGML_PQ2_0);
        gate1_fwht();
        cold_dram_gates();
        live_gates();
        std::cout << "ALL PTQ1_0 CARD-5 GATES PASSED\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "FAIL: " << e.what() << "\n";
        return 1;
    }
}
