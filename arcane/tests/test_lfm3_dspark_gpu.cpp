// SPDX-License-Identifier: MIT-0
// Standalone parity test. Use precise FP32 divide/sqrt and -ffp-contract=off.
// No target graph, target weights, or test-only device kernels. --gguf [PATH]
// additionally runs the real sidecar with synthetic target callbacks.
#include <sycl/sycl.hpp>
#include "../src/models/lfm3_dspark_core.hpp"

#include <filesystem>
#include <iostream>

namespace {
using namespace b70::lfm3::dspark;
void check(bool ok, const char* message) {
    if (!ok) throw std::runtime_error(message);
}
struct Allocation {
    sycl::queue& q;
    std::byte* p;
    Allocation(sycl::queue& queue, size_t bytes)
        : q(queue), p(sycl::malloc_device<std::byte>(bytes, queue)) {
        if (!p) throw std::bad_alloc();
    }
    Allocation(const Allocation&) = delete;
    Allocation& operator=(const Allocation&) = delete;
    ~Allocation() {
        try { q.wait(); sycl::free(p, q); } catch (...) {}
    }
};
void synthetic(Layout& a, bool exact) {
    uint32_t state = 17;
    for (const auto& t : a.tensors) {
        if (t.type == 0) {
            auto* p = reinterpret_cast<float*>(a.base + t.offset);
            std::fill_n(p, t.bytes / 4, t.cols == 1 ? 0.0f : 1.0f);
        } else if (!exact && !t.name.starts_with("markov_")) {
            auto* p = reinterpret_cast<Half*>(a.base + t.offset);
            for (size_t i = 0; i < t.bytes / 2; ++i) {
                state = 1664525u * state + 1013904223u;
                p[i] = to_half(float(int(state >> 24) - 128) / 4096);
            }
        }
    }
    const int e = a.shape.hidden;
    auto& w = a.w;
    if (exact) {
        // The anchor and masks have channel zero clear. Only the prefix
        // contributes V. Uniform scores make each tile sum exact in FP32.
        for (int i = 0; i < e; ++i)
            w.fc[(size_t(i) * kTaps + i % kTaps) * e + i] = to_half(1);
        for (auto& l : w.layer) {
            for (int d = 0; d < 64; ++d) l.k[size_t(d) * e + d] = to_half(0.5f);
            l.v[0] = to_half(0.5f);
            l.o[e] = to_half(0.25f);
        }
    }
    // Last rank element, cross-group tie, final partial vocabulary tile,
    // and previous-token dependence. Only step two has zero confidence.
    w.w1[7 * kRank + 255] = to_half(2);
    w.w2[2 * kRank + 255] = w.w2[520 * kRank + 255] = to_half(2);
    w.w1[2 * kRank + 1] = to_half(4);
    w.w2[260 * kRank + 1] = to_half(1);
    w.w1[260 * kRank] = to_half(-256);
    w.conf[e] = to_half(1);
}

void compare(sycl::queue& q, Shape shape, bool exact, Gguf* file = nullptr) {
    const int prefix = exact ? 127 : 2;
    const int capacity = exact ? 521 : 16;
    const int e = shape.hidden, vocab = shape.vocab;
    HostStorage storage(capacity, shape);
    auto& a = storage.layout;
    if (file) {
        file->upload([&](size_t off, const std::byte* ptr, size_t bytes) {
            std::memcpy(a.base + off, ptr, bytes);
        });
    } else synthetic(a, exact);

    constexpr size_t guard = 256;
    Allocation device(q, a.bytes() + 2 * guard);
    Layout b(capacity, shape, device.p + guard);
    q.memset(device.p, 0x5a, guard);
    q.memset(b.base + b.bytes(), 0x5a, guard);
    q.memset(b.base + b.weight_bytes, 0, b.bytes() - b.weight_bytes);
    for (size_t off = 0; off < a.weight_bytes; ) {
        const size_t n = std::min(size_t{4} << 20, a.weight_bytes - off);
        q.memcpy(b.base + off, a.base + off, n);
        off += n;
    }
    q.wait_and_throw();
    Session<Cpu> cpu(a, Cpu{});
    Session<Gpu> gpu(b, Gpu(q));
    const size_t elements = size_t(kLayers) * capacity * shape.kv();
    std::vector<Half> snapshot(elements);
    auto check_kv = [&] {
        q.memcpy(snapshot.data(), b.s.keys, elements * sizeof(Half));
        q.wait_and_throw();
        check(std::equal(snapshot.begin(), snapshot.end(), a.s.keys), "key bits or write past accepted prefix");
        q.memcpy(snapshot.data(), b.s.values, elements * sizeof(Half));
        q.wait_and_throw();
        check(std::equal(snapshot.begin(), snapshot.end(), a.s.values), "value bits or write past accepted prefix");
    };
    auto commit = [&](int m, int n) {
        std::vector<float> taps(size_t(m) * e);
        for (int t = 0; t < kTaps; ++t) {
            for (size_t i = 0; i < taps.size(); ++i)
                taps[i] = float(int((i * 13 + t * 17) % 61) - 30) / 32;
            cpu.capture_tap(t, taps.data(), m);
            q.memcpy(b.s.h, taps.data(), taps.size() * sizeof(float));
            gpu.capture_tap(t, b.s.h, m);
            q.wait_and_throw();
        }
        cpu.commit_taps(n, cpu.ctx_len());
        gpu.commit_taps(n, gpu.ctx_len());
        check(cpu.ctx_len() == gpu.ctx_len(), "prefix length");
        check_kv();
    };

    auto draft = [&](int m, float threshold) {
        std::vector<float> embeddings(size_t(m) * e), logits(size_t(m) * vocab);
        std::vector<float> ref(embeddings.size()), observed(embeddings.size());
        std::vector<int32_t> want, got;
        std::vector<float> wc, gc;
        auto make_inputs = [&](const int32_t* ids, int rows) {
            check(rows == m && ids[0] == 7, "anchor");
            for (int r = 0; r < m; ++r) {
                if (r) check(ids[r] == shape.mask, "mask");
                for (int i = 0; i < e; ++i) {
                    const float x = float((i * 7 + ids[r]) % 43 - 21) / 16;
                    embeddings[size_t(r) * e + i] = (exact && !i) ? 0.0f : x;
                }
            }
        };
        auto make_logits = [&](const float* x) {
            for (int r = 0; r < m; ++r) {
                auto* row = logits.data() + size_t(r) * vocab;
                std::fill_n(row, vocab, 0.0f);
                row[0] = 1.0f;
                if (file) {
                    for (int v = 0; v < vocab; ++v) row[v] = x[size_t(r) * e + v % e] * 0.125f;
                }
            }
        };
        cpu.draft_block(7, cpu.ctx_len(), m, threshold,
            [&](const int32_t* ids, int rows, float* x) {
                make_inputs(ids, rows);
                std::copy(embeddings.begin(), embeddings.end(), x);
            },
            [&](const float* x, int, float* y) {
                std::copy_n(x, ref.size(), ref.data());
                make_logits(x);
                std::copy(logits.begin(), logits.end(), y);
            }, want, &wc);
        gpu.draft_block(7, gpu.ctx_len(), m, threshold,
            [&](const int32_t* ids, int rows, float* x) {
                make_inputs(ids, rows);
                q.memcpy(x, embeddings.data(), embeddings.size() * sizeof(float));
            },
            [&](const float* x, int, float* y) {
                q.memcpy(observed.data(), x, observed.size() * sizeof(float));
                q.wait_and_throw();
                make_logits(observed.data());
                q.memcpy(y, logits.data(), logits.size() * sizeof(float));
            }, got, &gc);
        check(got == want && wc.size() == gc.size(), "different draft IDs or stop position");
        if (!file && m >= 2) check(got.size() >= 2 && got[0] == 2 && got[1] == 260, "Markov chain");
        if (exact && threshold > 0) check(got.size() == 2 && gpu.stats().last_conf == 0, "confidence gate");
        auto same = [&](float x, float y) {
            return std::isfinite(x) && std::isfinite(y) &&
                (exact ? std::bit_cast<uint32_t>(x) == std::bit_cast<uint32_t>(y)
                       : std::abs(x - y) <= 3e-4f * (1 + std::abs(x)));
        };
        for (size_t i = 0; i < ref.size(); ++i) check(same(ref[i], observed[i]), "final norm");
        for (size_t i = 0; i < wc.size(); ++i) check(same(wc[i], gc[i]), "confidence");
        check(same(cpu.stats().last_conf, gpu.stats().last_conf), "last confidence");
        check_kv();
    };
    if (!file) draft(1, 0);
    commit(exact ? 512 : 3, prefix);
    draft(file ? 2 : 9, 0);
    if (!file) {
        draft(7, exact ? 0.5f : 0.0f);
        commit(4, 0);
        commit(3, 1);
        draft(1, 0);
        cpu.reset();
        gpu.reset();
        check(gpu.ctx_len() == 0, "reset");
        draft(1, 0);
    }
    for (const auto* addr : {device.p, b.base + b.bytes()}) {
        std::array<unsigned char, guard> bytes{};
        q.memcpy(bytes.data(), addr, guard);
        q.wait_and_throw();
        check(std::all_of(bytes.begin(), bytes.end(), [](auto x) { return x == 0x5a; }), "USM guard");
    }
    std::cout << (file ? "GGUF" : exact ? "bit-exact synthetic" : "dense synthetic")
              << " PASS calls=" << gpu.stats().draft_calls << " tokens=" << gpu.stats().drafted_tokens << '\n';
}
} // namespace

int main(int argc, char** argv) try {
    if (argc > 3 || (argc > 1 && std::string_view(argv[1]) != "--gguf"))
        throw std::invalid_argument("usage: test [--gguf [PATH]]");
    sycl::device dev(sycl::gpu_selector_v);
    sycl::context ctx(dev);
    sycl::queue q(ctx, dev, sycl::property::queue::in_order{});
    compare(q, {256, 64, 521, 519}, true);
    compare(q, {512, 96, 521, 519}, false);
    if (argc > 1) {
        const std::string path = argc == 3 ? argv[2] :
            "/mnt/fast-ai/llm-models/LFM2.5-24B-A2B-GGUF/LFM2.5-24B-A2B-DSpark-F16.gguf";
        if (argc == 2 && !std::filesystem::exists(path)) std::cout << "GGUF SKIPPED (sidecar absent)\n";
        else {
            Gguf file(path);
            compare(q, {}, false, &file);
        }
    } else std::cout << "GGUF SKIPPED (use --gguf to enable)\n";
    std::cout << "LFM3_DSPARK_GPU PASS\n";
    return 0;
} catch (const std::exception& ex) {
    std::cerr << "LFM3_DSPARK_GPU FAIL: " << ex.what() << '\n';
    return 1;
}
