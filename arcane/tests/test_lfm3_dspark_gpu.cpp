// SPDX-License-Identifier: MIT-0
// Standalone parity test. Use precise FP32 divide/sqrt and -ffp-contract=off.
// No target graph, target weights, or test-only device kernels. --gguf [PATH]
// additionally runs the real sidecar with synthetic target callbacks.
// --bench measures the five-layer sidecar with resident synthetic target
// embeddings and logits. Target lookup, Q8_0 LM head and scaling are excluded.
#include <sycl/sycl.hpp>
#include "../src/models/lfm3_dspark_core.hpp"

#include <chrono>
#include <filesystem>
#include <iomanip>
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
        // Projections, RMS, confidence and Markov keep the CPU residue
        // classes, FMA order and halving tree (zero ULP for the dot products).
        // The existing end-to-end bound covers FP32 split softmax vs the
        // unsplit double oracle. It never applies to KV bits or token IDs.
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

struct Noise {
    uint32_t state = 0x312ea499u;
    float operator()() {
        state ^= state << 13;
        state ^= state >> 17;
        state ^= state << 5;
        return float(state >> 8) * 0x1p-23f - 1.0f;
    }
};

void check_linear(sycl::queue& q) {
    Noise noise;
    struct Case { int m, k, n, shift; };
    for (auto [m, k, n, shift] : {
             Case{1, 8, 1, 0}, Case{3, 72, 13, 0}, Case{5, 64, 8, 0}, Case{7, 2048, 17, 0},
             Case{9, 80, 9, 0}, Case{17, 104, 5, 0}, Case{256, 256, 11, 0}, Case{512, 73, 7, 0},
             Case{9, 128, 13, 1}, Case{8, 1, 3, 1}}) {
        std::vector<float> x(m * k + shift), ref(m * n + 2), got(ref.size());
        std::vector<Half> w(n * k + shift);
        for (auto& f : x) f = noise();
        for (auto& f : ref) f = noise();
        for (auto& f : w) f = to_half(noise());
        Allocation dx(q, x.size() * 4), dw(q, w.size() * 2), dy(q, ref.size() * 4);
        q.memcpy(dx.p, x.data(), x.size() * 4);
        q.memcpy(dw.p, w.data(), w.size() * 2);
        q.memcpy(dy.p, ref.data(), ref.size() * 4);
        q.wait_and_throw();
        for (bool add : {false, true}) {
            Cpu{}.linear(x.data() + shift, w.data() + shift, ref.data() + 1, m, k, n, add);
            Gpu(q).linear(reinterpret_cast<float*>(dx.p) + shift, reinterpret_cast<Half*>(dw.p) + shift,
                          reinterpret_cast<float*>(dy.p) + 1, m, k, n, add);
            q.memcpy(got.data(), dy.p, got.size() * 4);
            q.wait_and_throw();
            check(!std::memcmp(ref.data(), got.data(), ref.size() * 4), "linear bits or output guard");
        }
    }
}

void check_primitives(sycl::queue& q) {
    constexpr Shape shape{512, 96, 521, 519};
    constexpr int capacity = 272;
    HostStorage host(capacity, shape);
    auto& a = host.layout;
    Allocation device(q, a.bytes());
    Layout b(capacity, shape, device.p);
    Gpu gpu(q);
    Noise noise;
    const int kv = shape.kv();
    for (int i = 0; i < kBlock * shape.hidden; ++i) a.s.q[i] = noise();
    for (int i = 0; i < capacity * kv; ++i) {
        a.s.keys[i] = to_half(noise());
        a.s.values[i] = to_half(noise());
        a.s.k[i] = noise();
        a.s.v[i] = noise();
    }
    // At ctx=0, rows=1 this value would round to 1 in a persisted suffix.
    a.s.v[0] = 1.00037f;
    q.memcpy(b.base, a.base, a.bytes());
    q.wait_and_throw();
    for (int m = 1; m <= kBlock; ++m) {
        const int shift = m % 2;
        for (int ctx : {0, 31, 127, 128, 255}) {
            Cpu{}.attention(a.s, a.s.keys + shift, a.s.values + shift, ctx, m, shape);
            gpu.attention(b.s, b.s.keys + shift, b.s.values + shift, ctx, m, shape);
            std::vector<float> got(m * shape.hidden);
            q.memcpy(got.data(), b.s.attn, got.size() * 4);
            q.wait_and_throw();
            for (size_t i = 0; i < got.size(); ++i) {
                const float ref = a.s.attn[i];
                // Bounded unit inputs, at most 128 FP32 FMAs per tile
                // plus rescaling. The independent CPU softmax uses double.
                check(std::abs(got[i] - ref) <= 3e-5f * (1 + std::abs(ref)), "attention vs double");
            }
            if (!ctx && m == 1) check(got[0] == a.s.v[0], "ephemeral V rounded");
        }
    }
    bool rejected = false;
    try { gpu.attention(b.s, b.s.keys, b.s.values, 0, kBlock + 1, shape); }
    catch (const std::invalid_argument&) { rejected = true; }
    check(rejected, "accepted oversized attention block");

    // Cancel dense confidence and Markov dots exactly. Every block must
    // return its lowest ID at score zero, including the final partial one.
    for (int i = 0; i < kRank; ++i) a.w.w1[i] = to_half(noise());
    for (int i = 0; i < shape.hidden; ++i) a.s.xn[i] = noise();
    for (int i = 0; i < shape.hidden + kRank; ++i) a.w.conf[i] = to_half(noise());
    const float u = cpu_sum<64>(shape.hidden, [&](int i, float z) {
        return std::fma(from_half(a.w.conf[i]), a.s.xn[i], z);
    });
    const float v = cpu_sum<64>(kRank, [&](int i, float z) {
        return std::fma(from_half(a.w.conf[shape.hidden + i]), from_half(a.w.w1[i]), z);
    });
    a.w.bias[0] = -(u + v);
    for (int id = 0; id < shape.vocab; ++id) {
        auto* row = a.w.w2 + id * kRank;
        for (int i = 0; i < kRank; ++i) row[i] = to_half(noise());
        a.s.logits[id] = -cpu_sum<16>(kRank, [&](int i, float z) {
            return std::fma(from_half(row[i]), from_half(a.w.w1[i]), z);
        });
    }
    q.memcpy(b.base, a.base, a.bytes());
    const auto tied = gpu.propose(b, 0, 1, 0);
    check(!tied.bad && tied.count == 1 && tied.ids[0] == 0 && tied.last == 0.5f, "dense Markov tie");
    std::array<Candidate, (shape.vocab + 31) / 32> winners{};
    q.memcpy(winners.data(), b.s.winners, sizeof(winners));
    q.wait_and_throw();
    for (size_t i = 0; i < winners.size(); ++i)
        check(winners[i].score == 0 && winners[i].id == int(i * 32), "Markov dot or local tie");
    // Preserve scalar alignment but force the narrow path for W1/W2,
    // confidence and hidden reads.
    Allocation shifted(q, a.bytes() + sizeof(float));
    Layout narrow(capacity, shape, shifted.p + sizeof(float));
    q.memcpy(narrow.base, a.base, a.bytes());
    const auto scalar = gpu.propose(narrow, 0, 1, 0);
    check(!scalar.bad && scalar.count == 1 && scalar.ids[0] == 0 && scalar.last == 0.5f, "unaligned proposal");
    const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
    for (const float poison : {inf, -inf, nan}) {
        q.memcpy(b.s.logits + shape.vocab - 1, &poison, sizeof(float));
        const auto stopped = gpu.propose(b, 0, 1, 0.75f);
        check(!stopped.bad && stopped.count == 0, "confidence stop inspected bad logits");
        check(gpu.propose(b, 0, 1, 0).bad, "nonfinite losing score did not poison row");
        Candidate last{};
        q.memcpy(&last, b.s.winners + winners.size() - 1, sizeof(last));
        q.wait_and_throw();
        check(last.id == -1, "poisoned tile missing sentinel");
    }
    q.memcpy(b.s.logits + shape.vocab - 1, a.s.logits + shape.vocab - 1, sizeof(float));
    q.memcpy(b.w.bias, &inf, sizeof(float));
    check(gpu.propose(b, 0, 1, 1).bad, "nonfinite confidence");
    for (const float poison : {inf, nan, 65536.0f}) {
        for (auto* ptr : {b.s.k, b.s.v}) {
            q.memset(b.s.k, 0, kv * sizeof(float));
            q.memset(b.s.v, 0, kv * sizeof(float));
            q.memcpy(ptr + kv - 1, &poison, sizeof(float));
            gpu.begin_store(b.s.bad);
            gpu.store(b.s.k, b.s.v, b.s.keys, b.s.values, kv, b.s.bad);
            rejected = false;
            try { gpu.end_store(b.s.bad); }
            catch (const std::invalid_argument&) { rejected = true; }
            check(rejected, "nonfinite stored KV");
        }
    }
    std::cout << "DSpark primitive parity PASS linear, attention, Markov, confidence, StoreKV\n";
}

// Wall time includes submission and completion, exactly one sample per
// invocation. Wait before starting too, so staging is never timed by accident.
template<class Run, class Setup>
void measure(sycl::queue& q, const char* name, Run run, Setup setup) {
    constexpr int warmup = 3, reps = 20;
    std::array<double, reps> samples{};
    using Clock = std::chrono::steady_clock;
    for (int i = -warmup; i < reps; ++i) {
        setup();
        q.wait_and_throw();
        const auto start = Clock::now();
        run();
        q.wait_and_throw();
        const auto end = Clock::now();
        if (i >= 0) samples[i] = std::chrono::duration<double, std::milli>(end - start).count();
    }
    std::sort(samples.begin(), samples.end());
    std::cout << name << '=' << std::fixed << std::setprecision(6)
              << (samples[reps / 2 - 1] + samples[reps / 2]) * 0.5 << '\n';
}

void bench(sycl::queue& q, Gguf* file) {
    constexpr Shape shape{};
    constexpr int spec = 7, batch = 256, capacity = 16384 + kBlock;
    constexpr int e = shape.hidden, ff = shape.ff, vocab = shape.vocab;
    const int kv = shape.kv();
    Allocation arena(q, Layout(capacity).bytes());
    Layout a(capacity, shape, arena.p);
    const auto& s = a.s;
    const auto& w = a.w;
    Noise noise;
    if (file) {
        file->upload([&](size_t off, const std::byte* data, size_t n) {
            q.memcpy(a.base + off, data, n);
            q.wait_and_throw();
        });
    } else {
        // Full production shapes. Include dense, high-entropy W1/W2 so the
        // sparse correctness fixture cannot turn into a bandwidth benchmark.
        for (const auto& t : a.tensors) {
            if (t.type == 1) {
                std::vector<Half> buf(t.bytes / sizeof(Half));
                for (auto& v : buf) v = to_half(noise() * 0.015625f);
                q.memcpy(a.base + t.offset, buf.data(), t.bytes);
                q.wait_and_throw();
            } else {
                q.fill(reinterpret_cast<float*>(a.base + t.offset), t.cols == 1 ? 0.0f : 1.0f, t.bytes / 4);
            }
        }
    }

    constexpr size_t tap_count = size_t(batch) * e;
    constexpr size_t embed_count = spec * e, logit_count = spec * vocab;
    std::vector<float> inputs(kTaps * tap_count + embed_count + logit_count);
    for (auto& x : inputs) x = noise();
    Allocation source(q, inputs.size() * sizeof(float));
    q.memcpy(source.p, inputs.data(), inputs.size() * sizeof(float));
    q.wait_and_throw();
    const auto* taps = reinterpret_cast<const float*>(source.p);
    const auto* embeddings = taps + kTaps * tap_count;
    const auto* logits = embeddings + embed_count;
    Gpu gpu(q);
    Session<Gpu> session(a, gpu);
    auto capture = [&] {
        for (int t = 0; t < kTaps; ++t) session.capture_tap(t, taps + t * tap_count, batch);
    };
    const auto ready = [] {};
    std::cout << "DSPARK_BENCH weights=" << (file ? "GGUF" : "synthetic")
              << " target=resident_synthetic_embeddings_and_logits target_lm_head=excluded"
              << " layers=" << kLayers << " timing=wall_median_ms warmup=3 reps=20\n";
    measure(q, "commit_256_ms", [&] { session.commit_taps(batch, 0); },
            [&] { session.reset(); capture(); });
    measure(q, "linear_commit_256_ms", [&] {
        gpu.linear(s.taps, w.fc, s.h, batch, kTaps * e, e);
        for (const auto& l : w.layer) {
            gpu.linear(s.xn, l.k, s.k, batch, e, kv);
            gpu.linear(s.xn, l.v, s.v, batch, e, kv);
        }
    }, ready);
    session.reset();
    std::vector<int32_t> drafts;
    for (const int ctx : {2048, 16384}) {
        // Populate every layer through the real commit path, outside timing.
        while (session.ctx_len() < ctx) {
            capture();
            session.commit_taps(batch, session.ctx_len());
        }
        auto draft = [&] {
            const int count = session.draft_block(7, ctx, spec, 0.0f,
                [&](const int32_t*, int, float* x) { q.memcpy(x, embeddings, embed_count * sizeof(float)); },
                [&](const float*, int, float* y) { q.memcpy(y, logits, logit_count * sizeof(float)); }, drafts);
            check(count == spec && session.ctx_len() == ctx, "incomplete benchmark draft");
        };
        measure(q, ctx == 2048 ? "draft_s7_2k_ms" : "draft_s7_16k_ms", draft, ready);
        // Use the final draft's resident Q/K/V and stream all five distinct
        // prefix caches. These are independent stage medians, not additive.
        measure(q, ctx == 2048 ? "attention_s7_2k_ms" : "attention_s7_16k_ms", [&] {
            for (int layer = 0; layer < kLayers; ++layer) {
                const size_t off = size_t(layer) * capacity * kv;
                gpu.attention(s, s.keys + off, s.values + off, ctx, spec, shape);
            }
        }, ready);
    }
    measure(q, "propose_s7_ms", [&] {
        const auto result = gpu.propose(a, 7, spec, 0);
        check(!result.bad && result.count == spec, "incomplete benchmark proposal");
    }, ready);
    measure(q, "linear_draft_s7_ms", [&] {
        for (const auto& l : w.layer) {
            gpu.linear(s.xn, l.q, s.q, spec, e, e);
            gpu.linear(s.xn, l.k, s.k, spec, e, kv);
            gpu.linear(s.xn, l.v, s.v, spec, e, kv);
            gpu.linear(s.attn, l.o, s.h, spec, e, e, true);
            gpu.linear(s.xn, l.gate, s.gate, spec, e, ff);
            gpu.linear(s.xn, l.up, s.up, spec, e, ff);
            gpu.linear(s.gate, l.down, s.h, spec, ff, e, true);
        }
    }, [&] { q.memcpy(s.h, embeddings, embed_count * sizeof(float)); });
}
} // namespace

int main(int argc, char** argv) try {
    bool run_bench = false, gguf = false, explicit_path = false;
    std::string path = "/mnt/fast-ai/llm-models/LFM2.5-24B-A2B-GGUF/LFM2.5-24B-A2B-DSpark-F16.gguf";
    for (int i = 1; i < argc; ++i) {
        const std::string_view arg(argv[i]);
        if (arg == "--bench" && !run_bench) run_bench = true;
        else if (arg == "--gguf" && !gguf) {
            gguf = true;
            if (i + 1 < argc && !std::string_view(argv[i + 1]).starts_with("--")) {
                path = argv[++i];
                explicit_path = true;
            }
        } else throw std::invalid_argument("usage: test_lfm3_dspark_gpu [--gguf [PATH]] [--bench]");
    }
    sycl::device dev(sycl::gpu_selector_v);
    sycl::context ctx(dev);
    sycl::queue q(ctx, dev, sycl::property::queue::in_order{});
    check_linear(q);
    check_primitives(q);
    compare(q, {256, 64, 521, 519}, true);
    compare(q, {512, 96, 521, 519}, false);
    if (gguf) {
        if (!explicit_path && !run_bench && !std::filesystem::exists(path))
            std::cout << "GGUF SKIPPED (sidecar absent)\n";
        else {
            Gguf file(path);
            compare(q, {}, false, &file);
            if (run_bench) bench(q, &file);
        }
    } else {
        std::cout << "GGUF SKIPPED (use --gguf to enable)\n";
        if (run_bench) bench(q, nullptr);
    }
    std::cout << "LFM3_DSPARK_GPU PASS\n";
    return 0;
} catch (const std::exception& ex) {
    std::cerr << "LFM3_DSPARK_GPU FAIL: " << ex.what() << '\n';
    return 1;
}
