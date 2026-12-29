// Standalone LFM3 Card-5 JIT verification. Build without AOT; run with ZE_AFFINITY_MASK=5.
#include "../src/models/lfm3_graph.hpp"
#include "tokenizer.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

constexpr const char* kModel = "/media/steve/extended-ssd/llm-models/canary-bench-p2/LFM3-1.7B-NVFP4.gguf";
using Clock = std::chrono::steady_clock;

void require(bool ok, const std::string& message) {
    if (!ok) throw std::runtime_error(message);
}

double seconds(Clock::time_point begin) {
    return std::chrono::duration<double>(Clock::now() - begin).count();
}

struct Generation {
    std::vector<int32_t> ids;
    std::string text;
    double prefill_s = 0.0;
    double decode_s = 0.0;
    int prefill_tokens = 0;
    int decode_calls = 0;
};

Generation generate(b70::Lfm3Graph& graph, const b70::GGUFTokenizer& tok,
                    const std::vector<int32_t>& prompt, int max_new, bool stop_at_eos) {
    require(!prompt.empty(), "empty prompt");
    require(prompt.size() <= b70::Lfm3Graph::MAX_PREFILL_CHUNK, "test prompt exceeds chunk");
    graph.reset();
    Generation result;
    result.prefill_tokens = static_cast<int>(prompt.size());
    const auto stops = tok.default_stop_ids();
    auto t0 = Clock::now();
    int32_t next = graph.forward_chunk(prompt.data(), static_cast<int>(prompt.size()), true);
    result.prefill_s = seconds(t0);
    result.ids.push_back(next);
    auto is_stop = [&](int32_t id) { return std::find(stops.begin(), stops.end(), id) != stops.end(); };

    t0 = Clock::now();
    for (int i = 1; i < max_new && !(stop_at_eos && is_stop(next)); ++i) {
        next = graph.forward_chunk(&next, 1, true);
        result.ids.push_back(next);
        ++result.decode_calls;
    }
    result.decode_s = seconds(t0);
    result.text = tok.decode(result.ids, true);
    return result;
}

bool contains_391(const std::string& text) {
    size_t p = text.find("391");
    while (p != std::string::npos) {
        const bool left = p == 0 || text[p - 1] < '0' || text[p - 1] > '9';
        const size_t e = p + 3;
        const bool right = e == text.size() || text[e] < '0' || text[e] > '9';
        if (left && right) return true;
        p = text.find("391", p + 1);
    }
    return false;
}

void print_ids(const std::vector<int32_t>& ids) {
    std::cout << "[";
    for (size_t i = 0; i < ids.size(); ++i) {
        if (i) std::cout << ",";
        std::cout << ids[i];
    }
    std::cout << "]";
}

void check_sliding_window() {
    // Zero scores give uniform weights. Tagged values expose an extra, missing,
    // or future position even when both prefill and decode use the same kernel.
    constexpr int width = 256, dim = 128, rows = width + 2, queries = 3;
    b70::DeviceContext dev(b70::enumerate_intel_gpus().at(0), 0);
    dev.allocs.reserve(4);
    auto* q = dev.alloc_dev<float>(queries * dim);
    auto* k = dev.alloc_dev<sycl::half>(rows * dim);
    auto* v = dev.alloc_dev<sycl::half>(rows * dim);
    auto* out = dev.alloc_dev<float>(queries * dim);
    std::vector<sycl::half> values(rows * dim, 0);
    std::fill_n(values.begin(), dim, 256);
    std::fill_n(values.begin() + dim, dim, 512);
    std::fill_n(values.begin() + width * dim, dim, 1024);
    std::fill_n(values.begin() + (width + 1) * dim, dim, 2048);
    dev.q.memset(q, 0, queries * dim * sizeof(float));
    dev.q.memset(k, 0, rows * dim * sizeof(sycl::half));
    dev.q.memcpy(v, values.data(), values.size() * sizeof(sycl::half));
    dev.q.wait_and_throw();
    b70::GqaSplitKWorkspace splitk_ws;
    splitk_ws.reserve(dev.q, b70::gqa_splitk_workspace_floats(queries, rows, 1, dim, width));
    b70::launch_gqa_attn_impl<false>(dev.q, q, k, v, nullptr, nullptr, nullptr, nullptr,
                                     out, queries, width - 1, 1, 1, dim, 1.0f, width, nullptr, 0, &splitk_ws);
    std::vector<float> actual(queries * dim);
    dev.q.memcpy(actual.data(), out, actual.size() * sizeof(float));
    dev.q.wait_and_throw();
    constexpr float expected[] = {3.0f, 6.0f, 12.0f};
    for (size_t i = 0; i < actual.size(); ++i)
        require(actual[i] == expected[i / dim], "incorrect causal sliding-window endpoints");
}

void run_mode(const b70::GGUFFile& gguf, const b70::GGUFTokenizer& tok, bool q8) {
    const char* mode = q8 ? "q8_0" : "f16";
    std::cout << "\n=== LFM3 mode=" << mode << " card=ZE_AFFINITY_MASK:5 ===\n";
    b70::Lfm3Graph graph(gguf, 0, 2048, q8);
    std::cout << "GATE1 LOAD PASS kv=" << mode << " ctx=2048 VRAM_MiB=" << std::fixed << std::setprecision(2)
              << static_cast<double>(graph.total_vram_bytes()) / (1024.0 * 1024.0) << "\n";

    std::vector<b70::ChatMessage> fib_msgs{{"user", "Write a short Python function to compute the nth Fibonacci number."}};
    const std::vector<int32_t> long_prompt = tok.encode_chat(fib_msgs, false);
    require(long_prompt.size() >= 20, "Fibonacci prompt shorter than 20 tokens");
    const std::vector<int32_t> prompt20(long_prompt.begin(), long_prompt.begin() + 20);

    graph.reset();
    auto rejected = [&](const int32_t* ids, int count) {
        try {
            graph.forward_chunk(ids, count, false);
        } catch (const std::logic_error&) {
            return graph.current_pos() == 0;
        }
        return false;
    };
    const int32_t negative = -1, past_vocab = gguf.cfg.vocab_size;
    std::vector<int32_t> oversized(b70::Lfm3Graph::MAX_PREFILL_CHUNK + 1, 0);
    require(rejected(nullptr, 1) && rejected(prompt20.data(), 0) && rejected(prompt20.data(), -1) &&
            rejected(oversized.data(), static_cast<int>(oversized.size())) &&
            rejected(&negative, 1) && rejected(&past_vocab, 1), "invalid input changed graph state or was accepted");
    const int32_t batch_next = graph.forward_chunk(prompt20.data(), 20, true);
    std::vector<int32_t> batch_ids{batch_next};
    for (int i = 1; i < 16; ++i) batch_ids.push_back(graph.forward_chunk(&batch_ids.back(), 1, true));

    graph.reset();
    int32_t serial_next = -1;
    for (int i = 0; i < 20; ++i) serial_next = graph.forward_chunk(&prompt20[i], 1, i == 19);
    require(serial_next == batch_next, "prefill/decode greedy top-1 mismatch");
    std::vector<int32_t> serial_ids{serial_next};
    for (int i = 1; i < 16; ++i) serial_ids.push_back(graph.forward_chunk(&serial_ids.back(), 1, true));
    require(serial_ids == batch_ids, "prefill/decode next-16 token mismatch");
    // Cross both sides of the seven-tap history boundary, reusing the caller's
    // pageable buffer immediately after each no-logits chunk.
    graph.reset();
    std::vector<int32_t> scratch(14);
    std::copy_n(prompt20.begin(), 3, scratch.begin());
    graph.forward_chunk(scratch.data(), 3, false);
    std::copy_n(prompt20.begin() + 3, 3, scratch.begin());
    graph.forward_chunk(scratch.data(), 3, false);
    std::copy_n(prompt20.begin() + 6, 14, scratch.begin());
    require(graph.forward_chunk(scratch.data(), 14, true) == batch_next, "mixed shortconv chunks changed top-1");
    std::cout << "GATE2 PREFILL_VS_SERIAL PASS next16=";
    print_ids(serial_ids);
    std::cout << "\n";

    std::vector<b70::ChatMessage> math_msgs{{"user", "What is 17 * 23? Reply with just the number."}};
    const std::string formatted_off = tok.format_chat(math_msgs, false);
    const std::string formatted_on = tok.format_chat(math_msgs, true);
    require(formatted_off.find("<|startoftext|><|im_start|>user\n") == 0, "LFM3 BOS/ChatML prefix mismatch");
    require(formatted_off.size() >= 15 && formatted_off.substr(formatted_off.size() - 15) == "<think></think>",
            "LFM3 non-thinking suffix mismatch");
    require(formatted_on.size() >= 7 && formatted_on.substr(formatted_on.size() - 7) == "<think>",
            "LFM3 thinking suffix mismatch");

    const Generation math_off = generate(graph, tok, tok.encode_chat(math_msgs, false), 128, true);
    require(contains_391(math_off.text), "thinking=false did not produce 391: " + math_off.text);
    std::cout << "GATE3 MATH thinking=false PASS text=" << std::quoted(math_off.text) << " ids=";
    print_ids(math_off.ids);
    std::cout << "\n";

    const Generation math_reset = generate(graph, tok, tok.encode_chat(math_msgs, false), 128, true);
    require(math_reset.ids == math_off.ids, "reset did not reproduce bit-exact math token IDs");
    std::cout << "GATE4 RESET PASS bit_exact_tokens=" << math_reset.ids.size() << "\n";

    const Generation math_on = generate(graph, tok, tok.encode_chat(math_msgs, true), 128, true);
    require(contains_391(math_on.text), "thinking=true did not produce 391: " + math_on.text);
    std::cout << "GATE3 MATH thinking=true PASS text=" << std::quoted(math_on.text) << " ids=";
    print_ids(math_on.ids);
    std::cout << "\n";

    const Generation fib = generate(graph, tok, long_prompt, 64, false);
    require(fib.ids.size() == 64, "Fibonacci generation did not produce 64 tokens");
    const double prefill_tps = fib.prefill_tokens / fib.prefill_s;
    const double decode_tps = fib.decode_calls > 0 ? fib.decode_calls / fib.decode_s : 0.0;
    std::cout << "GATE3 FIBONACCI PASS tokens=64 prefill=" << fib.prefill_tokens << "t/"
              << std::setprecision(6) << fib.prefill_s << "s=" << std::setprecision(2) << prefill_tps
              << "tok/s decode_calls=" << fib.decode_calls << "/" << std::setprecision(6) << fib.decode_s
              << "s=" << std::setprecision(2) << decode_tps << "tok/s VRAM_MiB="
              << static_cast<double>(graph.total_vram_bytes()) / (1024.0 * 1024.0) << "\n"
              << "FIBONACCI_TEXT=" << std::quoted(fib.text) << "\n";
    std::cout << "GATES1-4 PASS kv=" << mode << "\n";
}

} // namespace

int main(int argc, char** argv) {
    try {
        if (argc > 2) {
            std::cerr << "usage: test_lfm3_gpu [model.gguf]\n";
            return 2;
        }
        const char* affinity = std::getenv("ZE_AFFINITY_MASK");
        require(affinity && std::string(affinity) == "5", "run with ZE_AFFINITY_MASK=5");
        const std::string path = argc == 2 ? argv[1] : kModel;
        b70::GGUFFile gguf(path);
        require(gguf.cfg.arch == "lfm3", "model is not lfm3");
        const b70::GGUFTokenizer tok = b70::GGUFTokenizer::from_gguf(path);
        require(tok.arch == "lfm3" && tok.pre_type == "lfm2" && tok.bos_id == 124894,
                "LFM3 tokenizer identity mismatch");
        check_sliding_window();
        run_mode(gguf, tok, false);
        run_mode(gguf, tok, true);
        std::cout << "\nALL_LFM3_CARD5_GATES PASS FP16_AND_Q8\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << "LFM3_GATE_FAIL: " << e.what() << "\n";
        return 1;
    }
}
