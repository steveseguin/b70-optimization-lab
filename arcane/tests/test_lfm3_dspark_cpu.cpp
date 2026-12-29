// SPDX-License-Identifier: MIT-0
// Build with -DB70_SHARED_HOST_ONLY and -ffp-contract=off. No SYCL headers.
#include "../src/models/lfm3_dspark_core.hpp"

#include <filesystem>
#include <iostream>

namespace {
using namespace b70::lfm3::dspark;
int checks = 0;
void check(bool ok, const char* msg) {
    if (!ok) throw std::runtime_error(msg);
    ++checks;
}
template<class F> void invalid(F f) {
    try { f(); } catch (const std::invalid_argument&) { ++checks; return; }
    throw std::runtime_error("invalid input accepted");
}
void near(double x, double y, double tol = 1e-5) { check(std::abs(x - y) <= tol, "numeric mismatch"); }

void real_file(const std::string& path) {
    Gguf file(path);
    const Layout l(kContext);
    check(l.tensors.size() == 62 && l.weight_bytes == Gguf::kFileBytes - Gguf::kHeaderBytes, "packed length");
    check(file.offsets().front() == Gguf::kHeaderBytes && file.offsets().back() + 8192 == Gguf::kFileBytes,
          "real start/end offsets");
    size_t chunks = 0, bytes = 0, tensor = 0, within = 0;
    file.upload([&](size_t off, const std::byte*, size_t n) {
        const auto& t = l.tensors.at(tensor);
        check(n && n <= (4u << 20) && off == t.offset + within && n <= t.bytes - within, "upload span");
        ++chunks;
        bytes += n;
        within += n;
        if (within == t.bytes) { ++tensor; within = 0; }
    });
    check(tensor == 62 && bytes == l.weight_bytes - 28, "all tensor payloads");
    // Mutate a private header copy, never the model on disk.
    std::vector<std::byte> header(Gguf::kHeaderBytes);
    std::ifstream in(path, std::ios::binary);
    in.read(reinterpret_cast<char*>(header.data()), header.size());
    check(bool(in), "read header");
    auto parse = [&] { return Gguf::parse(header, Gguf::kFileBytes); };
    check(parse() == file.offsets(), "repeat parse");
    auto corrupt = [&](size_t pos) {
        header.at(pos) ^= std::byte{1};
        invalid(parse);
        header.at(pos) ^= std::byte{1};
    };
    auto after = [&](std::string_view key) {
        const auto all = std::string_view(reinterpret_cast<const char*>(header.data()), header.size());
        const auto pos = all.find(key);
        check(pos != std::string_view::npos, "header key");
        return pos + key.size();
    };
    for (size_t pos : {0, 4, 8, 16, 31}) corrupt(pos);
    corrupt(after("dflash.target_layers") + 16);
    corrupt(after("dflash.rope.freq_base") + 4);
    corrupt(after("dflash.sample_from_anchor") + 4);
    corrupt(after("[PAD125017]") - 2);
    const size_t desc = after("conf_proj.weight");
    for (size_t i : {0, 4, 12, 20, 24, 31}) corrupt(desc + i);
    std::fill_n(header.begin() + desc + 24, 8, std::byte{0});
    invalid(parse); // aligned overlap with bias
    invalid([&] { Gguf::parse(header, Gguf::kFileBytes - 1); });
    std::cout << "GGUF PASS 32 metadata keys, 62 tensors, " << bytes << " finite payload bytes, "
              << chunks << " bounded reads, malformed headers rejected\n";
}

void primitives() {
    check((kTargetLayers == std::array<int, 5>{2, 10, 18, 26, 34}), "zero-based taps");
    check(Shape{}.kv() == 512 && Shape{}.heads() == 32 && kTapRows >= 512, "shape");
    invalid([] { Layout bad(-1); });
    invalid([] { Layout bad(kContext + 1); });
    invalid([] { Layout bad(5, {257, 64, 9, 8}); });
    invalid([] { Layout bad(5, {256, 64, 9, 9}); });
    for (int i = 0; i <= 65535; ++i)
        if ((i & 0x7c00) != 0x7c00) check(to_half(from_half(Half(i))) == i, "binary16 round trip");

    Cpu cpu;
    float x[64]{}, norm[64], rot[64];
    std::fill_n(norm, 64, 1.0f);
    norm[32] = 2;
    x[0] = 3;
    x[32] = 4;
    rotations(rot, 1, 1);
    cpu.rope(x, norm, rot, 1, 64);
    const double inv = 1.0 / std::sqrt(25.0 / 64 + kEps);
    near(x[0], (3 * std::cos(1.0) - 8 * std::sin(1.0)) * inv);
    near(x[32], (3 * std::sin(1.0) + 8 * std::cos(1.0)) * inv);
    check(x[1] == 0 && x[33] == 0, "split halves");
    rotations(rot, 131071, 1);
    near(rot[16], std::cos(131071.0 / std::sqrt(1e7)), 1e-7);

    // Two KV heads, all four siblings, an FP16 prefix, and a future row
    // with a higher logit. A causal implementation fails on query zero.
    HostStorage mem(4, {512, 64, 12, 11});
    auto& s = mem.layout.s;
    for (int i = 0; i < 16; ++i) s.q[i * 64] = 8;
    for (int h = 0; h < 2; ++h) {
        s.keys[h * 64] = to_half(100);
        s.values[h * 64] = to_half(1 + h * 4);
        s.k[h * 64] = 100;
        s.k[128 + h * 64] = 101;
        s.v[h * 64] = 2 + h * 4;
        s.v[128 + h * 64] = 3.0003f + h * 4;
    }
    cpu.attention(s, s.keys, s.values, 1, 2, mem.layout.shape);
    for (int i = 0; i < 16; ++i)
        near(s.attn[i * 64], (3 + 3.0003 * std::exp(1.0)) / (2 + std::exp(1.0)) + (i % 8 / 4) * 4);
}

// A nontrivial five-layer fixture whose 4 query heads are identical. Every
// projection is diagonal within a head, so a separate 64-wide double model
// below can check the entire residual stream without using any Cpu operators.
constexpr Shape tiny{256, 256, 263, 262};
constexpr int E = 256, V = 263;
float input(int tok, int d) { return float((tok * 7 + d * 3) % 23 - 11) / 8; }
float tap(int row, int t, int d) { return input(9 * row + 5 * t, d); }
void diagonal(Half* w, int width, float scale) {
    for (int i = 0; i < width; ++i) w[size_t(i) * E + i] = to_half(scale);
}
void fixture(Layout& l) {
    auto& w = l.w;
    std::fill_n(w.enc_norm, E, 0.75f);
    std::fill_n(w.out_norm, E, 1.25f);
    for (int i = 0; i < E; ++i)
        for (int t = 0; t < kTaps; ++t) w.fc[(size_t(i) * kTaps + t) * E + i] = to_half((t + 1) / 8.0f);
    for (int j = 0; j < kLayers; ++j) {
        auto& b = w.layer[j];
        std::fill_n(b.attn_norm, E, 0.5f);
        std::fill_n(b.ffn_norm, E, 0.75f);
        std::fill_n(b.q_norm, 64, 0.25f);
        std::fill_n(b.k_norm, 64, 0.5f);
        diagonal(b.q, E, 0.5f);
        diagonal(b.k, 64, 0.75f);
        diagonal(b.v, 64, (j + 1) / 8.0f);
        diagonal(b.o, E, 0.5f);
        diagonal(b.gate, E, 0.5f);
        diagonal(b.up, E, 0.25f);
        diagonal(b.down, E, 0.5f);
    }
    // Anchor 7 -> tie {3,258} -> 261 -> 0. The last rank element
    // reverses the base winner. The confidence of the third row is low.
    w.w1[7 * kRank + 255] = to_half(2);
    w.w2[3 * kRank + 255] = w.w2[258 * kRank + 255] = to_half(2);
    w.w1[3 * kRank] = to_half(1);
    w.w2[261 * kRank] = to_half(4);
    w.w1[261 * kRank] = to_half(-1);
    w.conf[E] = to_half(1);
}
using Row = std::array<double, 64>;
Row rms(Row x, double scale) {
    double ss = 0;
    for (double a : x) ss += a * a;
    for (double& a : x) a *= scale / std::sqrt(ss / 64 + 1e-5);
    return x;
}
Row rotate(Row x, int pos) {
    for (int d = 0; d < 32; ++d) {
        const double a = pos / std::pow(1e7, d / 32.0);
        const double lo = x[d], hi = x[d + 32];
        x[d] = lo * std::cos(a) - hi * std::sin(a);
        x[d + 32] = hi * std::cos(a) + lo * std::sin(a);
    }
    return x;
}

void check_cache(const Layout& l, int n) {
    for (int r = 0; r < n; ++r) {
        Row enc{};
        for (int d = 0; d < 64; ++d)
            for (int t = 0; t < kTaps; ++t) enc[d] += tap(r, t, d) * (t + 1) / 8.0;
        enc = rms(enc, 0.75);
        Row key = enc;
        for (auto& a : key) a *= 0.75;
        key = rotate(rms(key, 0.5), r);
        for (int j = 0; j < 5; ++j) {
            for (int d = 0; d < 64; ++d) {
                const size_t index = (size_t(j) * l.capacity + r) * 64 + d;
                near(from_half(l.s.keys[index]), key[d], 0.0006);
                near(from_half(l.s.values[index]), enc[d] * (j + 1) / 8.0, 0.0006);
            }
        }
    }
}

void check_forward(const Layout& l, const float* actual, int ctx, int n) {
    std::vector<Row> h(n), q(n), k(ctx + n), v(ctx + n);
    for (int r = 0; r < n; ++r)
        for (int d = 0; d < 64; ++d) h[r][d] = input(r ? tiny.mask : 7, d);
    for (int j = 0; j < 5; ++j) {
        for (int r = 0; r < ctx; ++r) {
            for (int d = 0; d < 64; ++d) {
                const size_t index = (size_t(j) * l.capacity + r) * 64 + d;
                k[r][d] = from_half(l.s.keys[index]);
                v[r][d] = from_half(l.s.values[index]);
            }
        }
        for (int r = 0; r < n; ++r) {
            const Row xn = rms(h[r], 0.5);
            for (int d = 0; d < 64; ++d) {
                q[r][d] = xn[d] * 0.5;
                k[ctx + r][d] = xn[d] * 0.75;
                v[ctx + r][d] = xn[d] * (j + 1) / 8.0;
            }
            q[r] = rotate(rms(q[r], 0.25), ctx + r);
            k[ctx + r] = rotate(rms(k[ctx + r], 0.5), ctx + r);
        }
        for (int r = 0; r < n; ++r) {
            Row values{};
            double sum = 0;
            for (int t = 0; t < ctx + n; ++t) {
                double dot = 0;
                for (int d = 0; d < 64; ++d) dot += q[r][d] * k[t][d];
                const double p = std::exp(dot / 8);
                sum += p;
                for (int d = 0; d < 64; ++d) values[d] += p * v[t][d];
            }
            for (int d = 0; d < 64; ++d) h[r][d] += 0.5 * values[d] / sum;
            const Row xn = rms(h[r], 0.75);
            for (int d = 0; d < 64; ++d) {
                const double g = xn[d] / 2;
                h[r][d] += g / (1 + std::exp(-g)) * xn[d] / 8;
            }
        }
    }
    for (int r = 0; r < n; ++r) {
        const Row y = rms(h[r], 1.25);
        for (int i = 0; i < E; ++i) near(actual[r * E + i], y[i % 64], 3e-5);
    }
}

void full_model() {
    HostStorage host(512, tiny);
    auto& l = host.layout;
    fixture(l);
    Session<Cpu> model(l, Cpu{});
    std::vector<float> x(512 * E);
    auto capture = [&](int start, int n) {
        for (int t = 4; t >= 0; --t) {
            for (int r = 0; r < n; ++r)
                for (int d = 0; d < E; ++d) x[r * E + d] = tap(start + r, t, d % 64);
            model.capture_tap(t, x.data(), n);
        }
    };
    invalid([&] { model.capture_tap(-1, x.data(), 1); });
    invalid([&] { model.capture_tap(5, x.data(), 1); });
    invalid([&] { model.capture_tap(0, nullptr, 1); });
    invalid([&] { model.capture_tap(0, x.data(), 513); });
    invalid([&] { model.commit_taps(-1, 0); });
    invalid([&] { model.commit_taps(1, 0); });
    invalid([&] { model.commit_taps(0, 1); });
    invalid([&] { model.commit_taps(std::numeric_limits<int>::max(), 0); });
    model.capture_tap(0, x.data(), 1);
    invalid([&] { model.capture_tap(0, x.data(), 1); });
    invalid([&] { model.commit_taps(1, 0); });
    model.commit_taps(0, 0);
    capture(0, 512);
    model.commit_taps(2, 0);
    check(model.ctx_len() == 2, "partial commit");
    invalid([&] { model.commit_taps(1, 2); });
    capture(2, 4);
    invalid([&] { model.commit_taps(5, 2); });
    invalid([&] { model.commit_taps(1, 0); });
    model.commit_taps(1, 2);
    check_cache(l, 3);
    const size_t kv_count = size_t(l.capacity) * 5 * 64;
    const std::vector<Half> keys(l.s.keys, l.s.keys + kv_count), values(l.s.values, l.s.values + kv_count);
    auto unchanged = [&] {
        check(std::equal(keys.begin(), keys.end(), l.s.keys) && std::equal(values.begin(), values.end(), l.s.values),
              "persistent KV changed");
    };
    auto embed = [](const int32_t* ids, int n, float* h) {
        for (int r = 0; r < n; ++r) {
            check(ids[r] == (r ? tiny.mask : 7), "anchor and masks");
            for (int d = 0; d < E; ++d) h[r * E + d] = input(ids[r], d % 64);
        }
    };
    auto head = [&](const float* h, int n, float* logits) {
        check_forward(l, h, model.ctx_len(), n);
        std::fill_n(logits, n * V, 0.0f);
        for (int r = 0; r < n; ++r) logits[r * V] = 1;
    };
    std::vector<int32_t> drafts{99};
    std::vector<float> confs{99};
    auto run = [&](int n, float p, int anchor = 7, int pos = 3) {
        return model.draft_block(anchor, pos, n, p, embed, head, drafts, &confs);
    };
    invalid([&] { run(0, 0); });
    invalid([&] { run(10, 0); });
    invalid([&] { run(1, 0, V); });
    invalid([&] { run(1, 0, -1); });
    invalid([&] { run(2, 0, 7, 511); });
    invalid([&] { run(2, 0, 7, std::numeric_limits<int>::max()); });
    invalid([&] { run(1, std::numeric_limits<float>::quiet_NaN()); });
    invalid([&] { run(1, 1.01f); });
    check(run(9, 0) == 9 && drafts == std::vector<int32_t>({3, 261, 0, 0, 0, 0, 0, 0, 0}), "Markov chain");
    near(confs[0], 0.5);
    near(confs[1], 0.73105858);
    near(confs[2], 0.26894142);
    check(run(7, 0.5f) == 2 && drafts == std::vector<int32_t>({3, 261}) && confs.size() == 2, "strict p_min");
    near(model.stats().last_conf, 0.26894142);
    check(run(3, 0.51f) == 0 && drafts.empty() && confs.empty(), "reject anchor row");
    check(run(1, 0) == 1 && drafts.front() == 3, "Q=1");
    const auto& stats = model.stats();
    check(stats.draft_calls == 4 && stats.drafted_tokens == 12 && stats.early_stops == 2, "statistics");
    check(model.ctx_len() == 3, "draft advanced prefix");
    unchanged();
    capture(3, 7);
    model.commit_taps(0, 3);
    unchanged();
    model.reset();
    check(!model.ctx_len(), "reset");
    check(run(1, 0, 7, 0) == 1, "empty prefix");
    for (int r = 0; r < 3; ++r) { capture(r, 1); model.commit_taps(1, r); }
    unchanged();
    capture(3, 1);
    l.s.taps[0] = std::numeric_limits<float>::infinity();
    invalid([&] { model.commit_taps(1, 3); });
    check(model.ctx_len() == 3, "failed commit advanced prefix");
    model.commit_taps(0, 3);

    // Isolate both confidence inputs, the bias, invalid logits, and the
    // rule that a stopped row must never inspect its base logits.
    auto& w = l.w;
    std::fill_n(l.s.xn, E, 0.0f);
    std::fill_n(l.s.logits, V, 0.0f);
    w.bias[0] = -0.5f;
    w.conf[E + 255] = to_half(0.25f);
    w.conf[E - 1] = to_half(2);
    l.s.xn[E - 1] = 0.5f;
    near(Cpu{}.propose(l, 7, 1, 0).last, 0.73105858);
    l.s.logits[V - 1] = std::numeric_limits<float>::quiet_NaN();
    check(Cpu{}.propose(l, 7, 1, 0.9f).count == 0, "stop before scoring");
    invalid([&] { Cpu{}.propose(l, 7, 1, 0); });
    w.bias[0] = std::numeric_limits<float>::infinity();
    invalid([&] { Cpu{}.propose(l, 7, 1, 0); });
    near(sigmoid(-1000), 0);
    near(sigmoid(1000), 1);
    std::cout << "Synthetic PASS five layers, NeoX, GQA, FP16 commits, Q=1/3/7/9, Markov, confidence, rollback\n";
}
} // namespace

int main(int argc, char** argv) try {
    std::string path = "/mnt/fast-ai/llm-models/LFM2.5-24B-A2B-GGUF/LFM2.5-24B-A2B-DSpark-F16.gguf";
    const bool skip = argc == 2 && std::string_view(argv[1]) == "--skip-gguf";
    const bool explicit_path = argc == 3 && std::string_view(argv[1]) == "--gguf";
    if (explicit_path) path = argv[2];
    else if (argc != 1 && !skip) throw std::invalid_argument("usage: test [--skip-gguf | --gguf PATH]");
    primitives();
    full_model();
    if (skip) std::cout << "GGUF SKIPPED (--skip-gguf)\n";
    else if (!explicit_path && !std::filesystem::exists(path)) std::cout << "GGUF SKIPPED (sidecar absent)\n";
    else real_file(path);
    std::cout << "LFM3_DSPARK_CPU PASS checks=" << checks << '\n';
    return 0;
} catch (const std::exception& e) {
    std::cerr << "LFM3_DSPARK_CPU FAIL after " << checks << " checks: " << e.what() << '\n';
    return 1;
}
