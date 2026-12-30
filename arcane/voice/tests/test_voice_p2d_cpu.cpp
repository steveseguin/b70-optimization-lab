// arcane/voice/tests/test_voice_p2d_cpu.cpp
// gtest-free CPU tests for Silero VAD v6.3, the Kokoro-82M engine and its kernels.
// Kernel tests compare against naive reference loops written here from the definitions.
// Tests that need the staged weights print SKIPPED when the weights are absent, or fail if
// ARCANE_VOICE_REQUIRE_WEIGHTS=1. Weights root: $ARCANE_VOICE_WEIGHTS_DIR.
//
// Build: g++ -std=c++20 -O2 -Wall -Wextra -Werror -mavx2 -mfma -mf16c
//          arcane/voice/tests/test_voice_p2d_cpu.cpp -o /tmp/test_voice_p2d -pthread
// Scalar: drop the -m flags and add -DARCANE_VOICE_NO_AVX2=1.
// -DARCANE_VOICE_POISON_BUFFERS=1 fills new matrices with NaN to expose uninitialized reads.

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include "test_temp.hpp"
#include <vector>

#include "../audio_io.hpp"
#include "../g2p_en.hpp"
#include "../tts_kokoro.hpp"
#include "../vad_silero.hpp"

namespace {

namespace fs = std::filesystem;
using namespace arcane::voice;
using namespace arcane::voice::tts;
using detail::Mat;

struct Skip : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct TestCase {
    std::string name;
    std::function<void()> fn;
};
std::vector<TestCase>& registry() {
    static std::vector<TestCase> r;
    return r;
}
struct Registrar {
    Registrar(const char* n, std::function<void()> f) { registry().push_back({n, std::move(f)}); }
};
size_t g_checks = 0;

#define TEST_CASE(name) \
    static void test_##name(); \
    static ::Registrar reg_##name(#name, test_##name); \
    static void test_##name()

#define CHECK_MSG(cond, msg) do { \
    ++g_checks; \
    if (!(cond)) { \
        std::ostringstream o_; \
        o_ << "line " << __LINE__ << ": " #cond " | " << msg; \
        throw std::runtime_error(o_.str()); \
    } \
} while (0)
#define CHECK(cond) CHECK_MSG(cond, "")
#define CHECK_THROWS(expr) do { \
    ++g_checks; \
    bool threw_ = false; \
    try { (void)(expr); } catch (const std::exception&) { threw_ = true; } \
    if (!threw_) throw std::runtime_error("line " + std::to_string(__LINE__) + ": expected throw: " #expr); \
} while (0)

#define CHECK_THROWS_WITH(expr, needle) do { \
    ++g_checks; \
    bool matched_ = false; \
    try { (void)(expr); } catch (const std::exception& e_) { \
        matched_ = std::string(e_.what()).find(needle) != std::string::npos; \
    } \
    if (!matched_) throw std::runtime_error("line " + std::to_string(__LINE__) + ": expected throw containing '" + std::string(needle) + "': " #expr); \
} while (0)

std::string weights_dir() {
    const char* e = std::getenv("ARCANE_VOICE_WEIGHTS_DIR");
    return e ? e : "/mnt/raid-models/models/voice";
}
std::string need_file(const std::string& rel) {
    const std::string p = weights_dir() + "/" + rel;
    if (!fs::exists(p)) {
        const char* req = std::getenv("ARCANE_VOICE_REQUIRE_WEIGHTS");
        if (req && std::string(req) == "1") throw std::runtime_error("required weights missing: " + p);
        throw Skip("weights not found: " + p);
    }
    return p;
}

struct TempDir {
    std::string path;
    TempDir() {
        path = voice_test_temp("arcane_p2d_");
    }
    ~TempDir() { std::error_code ec; fs::remove_all(path, ec); }
};

std::mt19937& rng() {
    static std::mt19937 g(20261229);
    return g;
}
std::vector<float> randn(size_t n, float s = 1.0f) {
    std::normal_distribution<float> d(0.0f, s);
    std::vector<float> v(n);
    for (float& x : v) x = d(rng());
    return v;
}
Mat to_mat(const std::vector<float>& v, size_t c, size_t t) {
    Mat m(c, t);
    for (size_t i = 0; i < c; ++i) std::copy_n(v.data() + i * t, t, m.row(i));
    return m;
}
void check_close(const Mat& got, const std::vector<double>& want, double tol, const std::string& tag) {
    CHECK_MSG(got.channels() * got.length() == want.size(), tag << " size");
    double worst = 0.0;
    for (size_t c = 0; c < got.channels(); ++c) {
        for (size_t t = 0; t < got.length(); ++t) {
            const double e = std::fabs(static_cast<double>(got.row(c)[t]) - want[c * got.length() + t]);
            worst = std::isfinite(e) ? std::max(worst, e) : 1e30;
        }
    }
    CHECK_MSG(worst <= tol, tag << " max error " << worst);
}

std::vector<double> naive_conv(const std::vector<float>& x, size_t ci, size_t n, const std::vector<float>& w,
                               const std::vector<float>& b, size_t co, size_t k, size_t s, size_t d, size_t p) {
    const size_t len = (n + 2 * p - d * (k - 1) - 1) / s + 1;
    std::vector<double> y(co * len);
    for (size_t o = 0; o < co; ++o) for (size_t t = 0; t < len; ++t) {
        double a = static_cast<double>(b[o]);
        for (size_t i = 0; i < ci; ++i) for (size_t j = 0; j < k; ++j) {
            const size_t pos = t * s + j * d;
            if (pos >= p && pos - p < n) a += static_cast<double>(w[(o * ci + i) * k + j]) * static_cast<double>(x[i * n + pos - p]);
        }
        y[o * len + t] = a;
    }
    return y;
}

struct RawTensor {
    std::string name, dtype;
    std::vector<int64_t> shape;
    std::vector<uint8_t> bytes;
};

std::vector<uint8_t> f32_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> b(v.size() * sizeof(float));
    if (!v.empty()) std::memcpy(b.data(), v.data(), b.size());
    return b;
}

void write_raw_safetensors(const std::string& path, const std::vector<RawTensor>& ts) {
    std::string h = "{";
    size_t off = 0;
    for (const auto& t : ts) {
        std::string sh;
        for (int64_t d : t.shape) sh += (sh.empty() ? "" : ",") + std::to_string(d);
        h += (h.size() > 1 ? "," : "") + ("\"" + t.name + "\":{\"dtype\":\"" + t.dtype + "\",\"shape\":[" + sh +
             "],\"data_offsets\":[" + std::to_string(off) + "," + std::to_string(off + t.bytes.size()) + "]}");
        off += t.bytes.size();
    }
    h += "}";
    std::ofstream f(path, std::ios::binary);
    const uint64_t hl = h.size();
    f.write(reinterpret_cast<const char*>(&hl), 8);
    f.write(h.data(), static_cast<std::streamsize>(h.size()));
    for (const auto& t : ts) f.write(reinterpret_cast<const char*>(t.bytes.data()), static_cast<std::streamsize>(t.bytes.size()));
    if (!f) throw std::runtime_error("failed writing test safetensors: " + path);
}

void write_safetensors(const std::string& path, const std::vector<std::pair<std::string, std::vector<int64_t>>>& ts,
                       float value) {
    std::vector<RawTensor> raw;
    for (const auto& [name, shape] : ts) {
        size_t n = 1;
        for (int64_t d : shape) n *= static_cast<size_t>(d);
        raw.push_back({name, "F32", shape, f32_bytes(std::vector<float>(n, value))});
    }
    write_raw_safetensors(path, raw);
}

// ---------------------------------------------------------------------------
// Thread pool and kernels
// ---------------------------------------------------------------------------

TEST_CASE(thread_pool_runs_every_item_and_propagates_exceptions) {
    for (size_t threads : {1u, 2u, 7u}) {
        detail::ThreadPool pool(threads);
        CHECK(pool.size() == threads);
        for (size_t round = 0; round < 300; ++round) {
            const size_t n = round % 41;
            std::vector<std::atomic<int>> hits(n);
            for (auto& h : hits) h.store(0, std::memory_order_relaxed);
            pool.parallel_for(n, [&](size_t i) { hits[i].fetch_add(1, std::memory_order_relaxed); });
            CHECK(std::all_of(hits.begin(), hits.end(), [](const std::atomic<int>& h) { return h.load() == 1; }));
        }
        CHECK_THROWS(pool.parallel_for(64, [](size_t i) { if (i == 13) throw std::runtime_error("x"); }));
        std::vector<int> after(64, 0);
        pool.parallel_for(64, [&](size_t i) { after[i] = 1; }); // usable after an exception
        CHECK(std::count(after.begin(), after.end(), 1) == 64);
    }
}

TEST_CASE(conv_matches_naive_reference) {
    detail::ThreadPool pool(3);
    struct Case { size_t ci, co, n, k, d, p; };
    const Case cases[] = {{1, 1, 1, 1, 1, 0},   {3, 5, 7, 3, 1, 1},    {8, 8, 24, 3, 1, 1},  {6, 9, 25, 7, 3, 9},
                          {4, 6, 230, 11, 5, 25}, {5, 4, 97, 11, 3, 15}, {17, 22, 49, 7, 1, 3}, {2, 3, 10, 5, 1, 2}};
    for (const Case& c : cases) {
        const auto x = randn(c.ci * c.n), w = randn(c.ci * c.co * c.k), b = randn(c.co);
        const detail::Conv conv(w.data(), b.data(), c.co, c.ci, c.k, c.d, c.p);
        check_close(conv(pool, to_mat(x, c.ci, c.n)), naive_conv(x, c.ci, c.n, w, b, c.co, c.k, 1, c.d, c.p), 2e-5,
                    "conv k=" + std::to_string(c.k) + " d=" + std::to_string(c.d) + " n=" + std::to_string(c.n));
    }
    const std::vector<float> w(6, 1.0f);
    CHECK_THROWS(detail::Conv(w.data(), nullptr, 1, 2, 3, 1, 33)); // padding beyond the row margin
    CHECK_THROWS(detail::Conv(w.data(), nullptr, 1, 2, 3)(pool, Mat(1, 9))); // channel mismatch
    CHECK_THROWS(detail::Conv(w.data(), nullptr, 1, 2, 3)(pool, Mat(2, 2))); // shorter than the kernel
}

TEST_CASE(strided_conv_matches_naive_reference) {
    detail::ThreadPool pool(3);
    struct Case { size_t ci, co, n, k, s, p; };
    for (const Case& c : {Case{1, 1, 14, 3, 2, 1}, Case{22, 13, 121, 12, 6, 3}, Case{1, 22, 95, 20, 5, 0}}) {
        const auto x = randn(c.ci * c.n), w = randn(c.ci * c.co * c.k), b = randn(c.co);
        const detail::StridedConv conv(w.data(), b.data(), c.co, c.ci, c.k, c.s, c.p);
        check_close(conv(pool, to_mat(x, c.ci, c.n)), naive_conv(x, c.ci, c.n, w, b, c.co, c.k, c.s, 1, c.p), 3e-5,
                    "strided k=" + std::to_string(c.k));
    }
}

TEST_CASE(conv_transpose_matches_naive_reference) {
    detail::ThreadPool pool(3);
    struct Case { size_t ci, co, n, k, s, p; };
    for (const Case& c : {Case{5, 3, 9, 20, 10, 5}, Case{4, 6, 31, 12, 6, 3}, Case{2, 2, 1, 4, 2, 1}, Case{3, 2, 8, 5, 2, 1}}) {
        const auto x = randn(c.ci * c.n), w = randn(c.ci * c.co * c.k), b = randn(c.co);
        const size_t full = (c.n - 1) * c.s + c.k, len = full - 2 * c.p;
        std::vector<double> want(c.co * len);
        for (size_t o = 0; o < c.co; ++o) {
            std::vector<double> acc(full, static_cast<double>(b[o]));
            for (size_t i = 0; i < c.ci; ++i) for (size_t t = 0; t < c.n; ++t) for (size_t j = 0; j < c.k; ++j) {
                acc[t * c.s + j] += static_cast<double>(x[i * c.n + t]) * static_cast<double>(w[(i * c.co + o) * c.k + j]);
            }
            std::copy_n(acc.begin() + static_cast<std::ptrdiff_t>(c.p), len, want.begin() + static_cast<std::ptrdiff_t>(o * len));
        }
        const detail::ConvTranspose conv(w, b, c.ci, c.co, c.k, c.s, c.p);
        const Mat xm = to_mat(x, c.ci, c.n);
        const Mat y = conv(pool, xm);
        check_close(y, want, 2e-5, "transpose k=" + std::to_string(c.k));
        if (len < 2) continue;
        const Mat z = conv(pool, xm, true); // reflected sample in front
        CHECK(z.length() == len + 1);
        for (size_t o = 0; o < c.co; ++o) {
            CHECK(z.row(o)[0] == y.row(o)[1]);
            CHECK(std::equal(y.row(o), y.row(o) + len, z.row(o) + 1));
        }
    }
}

TEST_CASE(conv_transpose_and_repeat_columns_guards) {
    detail::ThreadPool pool(2);
    const std::vector<float> w(2 * 3 * 4, 0.25f), b(3, 0.1f);
    CHECK_THROWS(detail::ConvTranspose(w, b, 2, 3, 4, 0, 1));   // zero stride
    CHECK_THROWS(detail::ConvTranspose(w, b, 2, 3, 0, 2, 1));   // zero kernel
    CHECK_THROWS(detail::ConvTranspose(w, b, 0, 3, 4, 2, 1));   // zero input channels
    CHECK_THROWS(detail::ConvTranspose(w, b, 2, 0, 4, 2, 1));   // zero output channels
    CHECK_THROWS(detail::ConvTranspose(w, b, 2, 3, 5, 2, 1));   // wrong weight size
    CHECK_THROWS(detail::ConvTranspose(w, std::vector<float>(2, 0.1f), 2, 3, 4, 2, 1)); // wrong bias size
    const detail::ConvTranspose conv(w, b, 2, 3, 4, 2, 1);
    CHECK_THROWS(conv(pool, Mat(2, 0)));    // zero-length input
    CHECK_THROWS(conv(pool, Mat(3, 4)));    // channel mismatch
    CHECK_THROWS(detail::ConvTranspose{}(pool, Mat(2, 4))); // default-uninitialized object
    const Mat x = to_mat(randn(6), 2, 3);
    CHECK_THROWS(detail::repeat_columns(pool, x, {1, 1}, 2));      // reps.size() != x.length()
    CHECK_THROWS(detail::repeat_columns(pool, x, {1, 1, 2}, 5));   // sum(reps) != total
    CHECK_THROWS(detail::repeat_columns(pool, x, {4, 4, 4}, 2));   // overflow/total mismatch
    const Mat ok = detail::repeat_columns(pool, x, {2, 1, 1}, 4);
    CHECK(ok.length() == 4 && ok.row(0)[0] == x.row(0)[0] && ok.row(0)[1] == x.row(0)[0] &&
          ok.row(0)[2] == x.row(0)[1] && ok.row(0)[3] == x.row(0)[2]);
}

TEST_CASE(upsampling_block_matches_naive_reference) {
    // Isolate the depthwise ConvTranspose1d(k=3, s=2, p=1, op=1) and the nearest-neighbour skip
    // by making both convolutions identities. Residual: act(adain(pool(act(adain(x))))).
    detail::ThreadPool pool(2);
    const size_t ch = 4, n = 11;
    const auto x = randn(ch * n), w = randn(ch * 3), b = randn(ch);
    std::vector<float> eye(ch * ch * 3, 0.0f);
    for (size_t c = 0; c < ch; ++c) eye[(c * ch + c) * 3 + 1] = 1.0f;
    detail::AdainResBlock blk;
    blk.norm1 = blk.norm2 = detail::StyleAffine{std::vector<float>(2 * ch * 2, 0.0f), randn(2 * ch, 0.3f), ch, 2};
    blk.conv1 = blk.conv2 = detail::Conv(eye.data(), nullptr, ch, ch, 3, 1, 1);
    blk.pool_w = w;
    blk.pool_b = b;
    const float style[2] = {0.0f, 0.0f};
    auto adain_leaky = [&](std::vector<double>& v, size_t c) {
        double m = 0.0, q = 0.0;
        for (double a : v) m += a / static_cast<double>(v.size());
        for (double a : v) q += (a - m) * (a - m) / static_cast<double>(v.size());
        for (double& a : v) {
            a = (a - m) / std::sqrt(q + 1e-5) * (1.0 + static_cast<double>(blk.norm1.bias[c])) + static_cast<double>(blk.norm1.bias[ch + c]);
            if (a < 0) a *= 0.2;
        }
    };
    std::vector<double> want(ch * 2 * n);
    for (size_t c = 0; c < ch; ++c) {
        std::vector<double> r(x.begin() + static_cast<std::ptrdiff_t>(c * n), x.begin() + static_cast<std::ptrdiff_t>((c + 1) * n));
        adain_leaky(r, c);
        std::vector<double> full(2 * n + 2, 0.0);
        for (size_t t = 0; t < n; ++t) for (size_t j = 0; j < 3; ++j) full[2 * t + j] += r[t] * static_cast<double>(w[c * 3 + j]);
        std::vector<double> up(2 * n);
        for (size_t t = 0; t < 2 * n; ++t) up[t] = full[t + 1] + static_cast<double>(b[c]);
        adain_leaky(up, c);
        for (size_t t = 0; t < 2 * n; ++t) want[c * 2 * n + t] = (up[t] + static_cast<double>(x[c * n + t / 2])) / std::sqrt(2.0);
    }
    check_close(blk(pool, to_mat(x, ch, n), style), want, 1e-5, "upsampling block");
}

TEST_CASE(bilstm_matches_naive_reference) {
    detail::ThreadPool pool(2);
    const size_t in = 5, hid = 16, n = 9, rows = 4 * hid;
    const auto x = randn(in * n);
    struct W { std::vector<float> ih, hh, bi, bh; };
    std::vector<W> ws;
    for (int d = 0; d < 2; ++d) ws.push_back({randn(rows * in, 0.4f), randn(rows * hid, 0.3f), randn(rows, 0.2f), randn(rows, 0.2f)});
    auto mk = [&](const W& w) { return detail::BiLstm::make_direction(w.ih, w.hh, w.bi, w.bh, in, hid); };
    const detail::BiLstm lstm(mk(ws[0]), mk(ws[1]), hid);
    std::vector<double> want(2 * hid * n);
    auto sig = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
    for (size_t d = 0; d < 2; ++d) {
        std::vector<double> h(hid, 0.0), c(hid, 0.0), g(rows);
        for (size_t s = 0; s < n; ++s) {
            const size_t t = d ? n - 1 - s : s;
            for (size_t r = 0; r < rows; ++r) {
                g[r] = static_cast<double>(ws[d].bi[r]) + static_cast<double>(ws[d].bh[r]);
                for (size_t i = 0; i < in; ++i) g[r] += static_cast<double>(ws[d].ih[r * in + i]) * static_cast<double>(x[i * n + t]);
                for (size_t i = 0; i < hid; ++i) g[r] += static_cast<double>(ws[d].hh[r * hid + i]) * h[i];
            }
            for (size_t i = 0; i < hid; ++i) {
                c[i] = sig(g[hid + i]) * c[i] + sig(g[i]) * std::tanh(g[2 * hid + i]);
                h[i] = sig(g[3 * hid + i]) * std::tanh(c[i]);
                want[(d * hid + i) * n + t] = h[i];
            }
        }
    }
    check_close(lstm(pool, to_mat(x, in, n)), want, 3e-6, "bilstm");
}

#if ARCANE_VOICE_SIMD_X86
ARCANE_VOICE_TARGET_AVX2 static void check_large_sin_squared_avx2() {
    alignas(32) const float big[8] = {2.0e5f, -1.5e5f, 3.0e5f, -2.2e5f, 1e6f, -1e6f, 123456.5f, 1e9f};
    alignas(32) float out[8];
    const __m256 in_v = _mm256_load_ps(big);
    _mm256_store_ps(out, detail::sin_squared_avx2(in_v));
    for (size_t i = 0; i < 8; ++i) {
        const double s = std::sin(static_cast<double>(big[i]));
        CHECK_MSG(std::fabs(static_cast<double>(out[i]) - s * s) < 1e-6, "large sin_squared at " << big[i]);
    }
}
#endif

TEST_CASE(normalization_and_activation_match_definitions) {
    detail::ThreadPool pool(2);
    const size_t ch = 6, n = 531;
    const auto x = randn(ch * n, 3.0f);
    const detail::StyleAffine fc{randn(2 * ch * 4, 0.2f), randn(2 * ch, 0.2f), ch, 4};
    const auto style = randn(4);
    std::vector<float> alpha(ch);
    for (size_t c = 0; c < ch; ++c) alpha[c] = (c % 2 ? -1.0f : 1.0f) * (0.1f + 0.9f * static_cast<float>(c));
    for (const auto act : {detail::Act::none, detail::Act::leaky, detail::Act::snake}) {
        std::vector<double> want(ch * n);
        for (size_t c = 0; c < ch; ++c) {
            double gamma = static_cast<double>(fc.bias[c]), beta = static_cast<double>(fc.bias[ch + c]), m = 0.0, q = 0.0;
            for (size_t i = 0; i < 4; ++i) {
                gamma += static_cast<double>(fc.weight[c * 4 + i]) * static_cast<double>(style[i]);
                beta += static_cast<double>(fc.weight[(ch + c) * 4 + i]) * static_cast<double>(style[i]);
            }
            for (size_t t = 0; t < n; ++t) m += static_cast<double>(x[c * n + t]) / n;
            for (size_t t = 0; t < n; ++t) q += std::pow(static_cast<double>(x[c * n + t]) - m, 2.0) / n;
            for (size_t t = 0; t < n; ++t) {
                double v = (1.0 + gamma) * (static_cast<double>(x[c * n + t]) - m) / std::sqrt(q + 1e-5) + beta;
                const double a = static_cast<double>(alpha[c]);
                if (act == detail::Act::leaky && v < 0.0) v *= 0.2;
                if (act == detail::Act::snake) v += std::pow(std::sin(a * v), 2.0) / a;
                want[c * n + t] = v;
            }
        }
        const Mat in = to_mat(x, ch, n);
        Mat out(ch, n);
        detail::adain_act(pool, fc, style.data(), in, out, act, 0.2f, act == detail::Act::snake ? &alpha : nullptr);
        check_close(out, want, 2e-5, "adain act " + std::to_string(static_cast<int>(act)));
    }
    // Snake over a wide argument range, where range reduction matters.
    std::vector<float> v(4001), y(v.size());
    for (size_t i = 0; i < v.size(); ++i) v[i] = (static_cast<float>(i) - 2000.0f) * 0.05f;
    detail::affine_act(v.data(), y.data(), v.size(), 0.0f, 1.0f, 0.0f, detail::Act::snake, 1.7f);
    for (size_t i = 0; i < v.size(); ++i) {
        const float p = 1.7f * v[i];
        const double want = static_cast<double>(v[i]) + std::pow(std::sin(static_cast<double>(p)), 2.0) / static_cast<double>(1.7f);
        CHECK_MSG(std::fabs(static_cast<double>(y[i]) - want) < 2e-5, "snake at " << v[i]);
    }
    // Zero snake alpha must be guarded (safe_a = 1e-6), matching simd::snake_f32.
    std::vector<float> zero_a(v.size(), 0.0f);
    detail::affine_act(v.data(), zero_a.data(), v.size(), 0.0f, 1.0f, 0.0f, detail::Act::snake, 0.0f);
    for (size_t i = 0; i < v.size(); ++i) {
        const float s = std::sin(1e-6f * v[i]);
        CHECK_MSG(std::fabs(static_cast<double>(zero_a[i]) - (static_cast<double>(v[i]) + s * s / 1e-6f)) < 2e-4,
                  "zero-alpha snake");
    }
    // Large |alpha*x| >= 1e5 must fall back to accurate std::sin range reduction, not float pi folds.
#if ARCANE_VOICE_SIMD_X86
    if (simd::has_avx2_fma_f16c()) check_large_sin_squared_avx2();
#endif
    // Non-finite snake alpha is also guarded against zero division.
    std::vector<float> inf_in(8, 1.0f), inf_out(8, 0.0f);
    detail::affine_act_scalar(inf_in.data(), inf_out.data(), inf_in.size(), 0.0f, 1.0f, 0.0f, detail::Act::snake, 0.0f);
    for (float f : inf_out) CHECK(std::isfinite(f));
}

TEST_CASE(noise_generator_is_seeded_and_gaussian) {
    detail::NoiseGen a(7, 3), b(7, 3), c(8, 3), d(7, 4);
    double m = 0.0, q = 0.0;
    bool differs_seed = false, differs_stream = false;
    const size_t n = 200000;
    for (size_t i = 0; i < n; ++i) {
        const float v = a.gaussian();
        CHECK(v == b.gaussian());
        differs_seed |= v != c.gaussian();
        differs_stream |= v != d.gaussian();
        m += static_cast<double>(v) / n;
        q += static_cast<double>(v) * static_cast<double>(v) / n;
    }
    CHECK(differs_seed && differs_stream);
    CHECK_MSG(std::fabs(m) < 0.01 && std::fabs(q - 1.0) < 0.02, "mean " << m << " var " << q);
}

TEST_CASE(weight_norm_fusion) {
    TempDir tmp;
    // Non-uniform values and distinct per-row scales catch normalizing over the wrong axis.
    std::vector<float> v(2 * 3 * 4), g = {3.5f, -0.75f};
    for (size_t r = 0; r < 2; ++r) {
        for (size_t j = 0; j < 12; ++j) v[r * 12 + j] = (r == 0 ? 0.3f : -0.8f) * static_cast<float>(j + 1) + (r ? 1.7f : -2.3f);
    }
    std::vector<RawTensor> raw = {
        {"a.weight_g", "F32", {2, 1, 1}, f32_bytes(g)},
        {"a.weight_v", "F32", {2, 3, 4}, f32_bytes(v)},
        {"z", "F32", {1}, f32_bytes({0.5f})},
    };
    write_raw_safetensors(tmp.path + "/wn.safetensors", raw);
    detail::TensorBag bag(tmp.path + "/wn.safetensors");
    const auto w = bag.get_weight_norm("a", {2, 3, 4});
    for (size_t r = 0; r < 2; ++r) {
        double ss = 0.0;
        for (size_t j = 0; j < 12; ++j) ss += static_cast<double>(v[r * 12 + j]) * v[r * 12 + j];
        for (size_t j = 0; j < 12; ++j) {
            const double want = static_cast<double>(v[r * 12 + j]) * g[r] / std::sqrt(ss);
            CHECK_MSG(std::fabs(static_cast<double>(w[r * 12 + j]) - want) < 1e-6, "wn row " << r << " col " << j);
        }
    }
    CHECK(bag.used() == 2 && bag.weight_norm_pairs() == 1);
    CHECK(bag.unused() == std::vector<std::string>{"z"});
    CHECK_THROWS(bag.get_weight_norm("a", {2, 4, 3}));
    CHECK_THROWS(bag.get("missing", {1}));

    // Non-finite model tensors must be rejected by TensorBag::get / get_weight_norm.
    raw[1].bytes = f32_bytes(std::vector<float>(24, std::numeric_limits<float>::infinity()));
    write_raw_safetensors(tmp.path + "/wn_nan.safetensors", raw);
    detail::TensorBag bad_bag(tmp.path + "/wn_nan.safetensors");
    CHECK_THROWS(bad_bag.get_weight_norm("a", {2, 3, 4}));
}

// Fuses one weight-norm pair "a" of `g.size()` equally long rows.
std::vector<float> fuse_rows(const std::vector<float>& g, const std::vector<float>& v) {
    TempDir tmp;
    const std::string path = tmp.path + "/wn.safetensors";
    const int64_t rows = static_cast<int64_t>(g.size()), per = static_cast<int64_t>(v.size()) / rows;
    write_raw_safetensors(path, {{"a.weight_g", "F32", {rows, 1, 1}, f32_bytes(g)},
                                 {"a.weight_v", "F32", {rows, 1, per}, f32_bytes(v)}});
    detail::TensorBag bag(path);
    auto w = bag.get_weight_norm("a", {rows, 1, per});
    CHECK(bag.used() == 2 && bag.weight_norm_pairs() == 1 && bag.unused().empty());
    return w;
}

TEST_CASE(weight_norm_extreme_rows_stay_finite) {
    constexpr float kMax = std::numeric_limits<float>::max();
    const auto is_near = [](float got, double want) { return std::fabs(static_cast<double>(got) / want - 1.0) < 1e-6; };

    // The scale of these rows overflows float although the fused weights do not.
    auto w = fuse_rows({3e38f}, {1e-20f});
    CHECK_MSG(is_near(w[0], 3e30), "clamped norm, got " << w[0]); // 1e-20 * 3e38 / 1e-12
    w = fuse_rows({-3e38f}, {1e-20f});
    CHECK_MSG(is_near(w[0], -3e30), "negative g, got " << w[0]);
    w = fuse_rows({3e38f}, {0.0f, 0.0f, 0.0f});
    for (float x : w) CHECK_MSG(x == 0.0f, "zero row, got " << x);
    w = fuse_rows({-3e38f}, {3e-5f, -4e-5f}); // norm 5e-5, above the clamp
    CHECK_MSG(is_near(w[0], -1.8e38) && is_near(w[1], 2.4e38), "got " << w[0] << " " << w[1]);

    // An extreme row does not disturb its ordinary neighbours, which keep the plain float path.
    const std::vector<float> g = {3.5f, 3e38f, -0.75f, 0.0f, 4.0f};
    const std::vector<float> v = {0.3f, -1.7f, 2.9f, 1e-20f, 0.0f, -1e-20f, -0.8f, 0.1f, 1e-3f, 5.0f, 6.0f, 7.0f, 3.0f, 0.0f, 0.0f};
    w = fuse_rows(g, v);
    for (size_t r = 0; r < g.size(); ++r) {
        double ss = 0.0;
        for (size_t i = 0; i < 3; ++i) ss += static_cast<double>(v[r * 3 + i]) * static_cast<double>(v[r * 3 + i]);
        const double scale_d = static_cast<double>(g[r]) / std::max(std::sqrt(ss), 1e-12);
        for (size_t i = 0; i < 3; ++i) {
            const float got = w[r * 3 + i];
            if (r == 1) {
                CHECK(std::isfinite(got) && (i == 1 ? got == 0.0f : is_near(got, i == 0 ? 3e30 : -3e30)));
                continue;
            }
            const float want = v[r * 3 + i] * static_cast<float>(scale_d);
            CHECK_MSG(std::memcmp(&got, &want, sizeof got) == 0, "row " << r << " col " << i << ": " << got << " vs " << want);
        }
    }
    CHECK(w[12] == 4.0f);

    // Representability boundary. |w| <= |g| up to rounding, so only g near FLT_MAX can cross it.
    CHECK(fuse_rows({kMax}, {1.0f})[0] == kMax);   // float path, exactly FLT_MAX
    CHECK(fuse_rows({kMax}, {-0.5f})[0] == -kMax); // double path, exactly -FLT_MAX
    // Scan for rows that round past FLT_MAX in either path: they must be rejected by name.
    size_t rejected_float = 0, rejected_double = 0;
    for (int i = 1; i < 400 && (rejected_float == 0 || rejected_double == 0); ++i) {
        const float big = 1.0f + static_cast<float>(i) / 128.0f, small = big / 1024.0f;
        const float fw = big * static_cast<float>(static_cast<double>(kMax) / static_cast<double>(big));
        if (rejected_float == 0 && !std::isfinite(fw)) {
            ++rejected_float;
            CHECK_THROWS_WITH(fuse_rows({kMax}, {big}), "unrepresentable weight: a (row 0)");
        }
        const double dw = static_cast<double>(small) * (static_cast<double>(kMax) / static_cast<double>(small));
        if (rejected_double == 0 && dw > static_cast<double>(kMax)) {
            ++rejected_double;
            CHECK_THROWS_WITH(fuse_rows({1.0f, -kMax}, {1.0f, small}), "unrepresentable weight: a (row 1)");
        }
    }
    CHECK_MSG(rejected_float == 1 && rejected_double == 1, rejected_float << " " << rejected_double);

    // Non-finite stored values are still rejected by the tensor's own name.
    for (float bad : {std::numeric_limits<float>::infinity(), -std::numeric_limits<float>::infinity(),
                      std::numeric_limits<float>::quiet_NaN()}) {
        CHECK_THROWS_WITH(fuse_rows({bad}, {1.0f}), "a.weight_g");
        CHECK_THROWS_WITH(fuse_rows({1.0f}, {bad}), "a.weight_v");
    }
}

TEST_CASE(read_json_file_size_and_read_guards) {
    TempDir tmp;
    const std::string okp = tmp.path + "/ok.json";
    { std::ofstream f(okp); f << "{\"a\": 1}"; }
    CHECK(detail::read_json_file(okp).at("a").as_u64() == 1);
    const std::string emptyp = tmp.path + "/empty.json";
    { std::ofstream f(emptyp); }
    CHECK_THROWS(detail::read_json_file(emptyp));
    const std::string bigp = tmp.path + "/big.json";
    {
        std::ofstream f(bigp, std::ios::binary);
        f.seekp(16 * 1024 * 1024);
        f << "}";
    }
    CHECK_THROWS(detail::read_json_file(bigp)); // > 16 MiB cap
    CHECK_THROWS(detail::read_json_file(tmp.path)); // directory is unreadable
}

// ---------------------------------------------------------------------------
// Tokenizer
// ---------------------------------------------------------------------------

TEST_CASE(phoneme_mapping) {
    auto map = [](const char* s) { return KokoroTokenizer::to_kokoro_phonemes(s); };
    CHECK(map("ʧ ʤ eɪ aɪ oʊ aʊ Y") == "ʧ ʤ A I O W Y");
    CHECK(map("t͡ʃ d͡ʒ") == "ʧ ʤ"); // explicit tie-bar IPA affricates still normalize
    CHECK(map("tʃ dʒ") == "tʃ dʒ"); // cross-phone T+SH / D+ZH boundaries stay separate
    CHECK(map("ˈeɪ ˌoʊ") == "ˈA ˌO");
    CHECK(map("wˈɝld ˈʌðɚ") == "wˈɜɹld ˈʌðəɹ");
    CHECK(map("dɹˈɔɪŋ") == "dɹˈɔɪŋ"); // drawing: AO + IH, two vowels, not the OY diphthong
    CHECK(map("bˈYŋ") == "bˈYŋ");     // boing: OY already emitted as Y by g2p
    CHECK(map("ˈYŋk") == "ˈYŋk");     // oink
    CHECK(map("həlˈoʊ , wˈɝld !") == "həlˈO, wˈɜɹld!");
    CHECK(map("").empty());
    CHECK(map("\xE2\x82") == "\xE2\x82"); // truncated UTF-8 stays in bounds
}

TEST_CASE(g2p_affricate_and_oy_boundaries_survive_to_token_ids) {
    g2p::G2P g;
    g.load_cmudict(need_file("cmudict/cmudict.dict"));
    const auto cfg = detail::read_json_file(need_file("kokoro-82m/config.json"));
    const KokoroTokenizer tok(cfg.at("vocab"));
    for (const char* word : {"nutshell", "sweatshirt"}) {
        const auto e = tok.encode(g.text_to_ipa(word));
        CHECK_MSG(e.dropped.empty(), word);
        const int id_t = tok.id("t"), id_sh = tok.id("ʃ"), id_ch = tok.id("ʧ");
        bool adjacent_t_sh = false;
        for (size_t i = 0; i + 1 < e.ids.size(); ++i) {
            if (e.ids[i] == id_t && e.ids[i + 1] == id_sh) adjacent_t_sh = true;
        }
        CHECK_MSG(adjacent_t_sh, word << " must keep T and SH separate");
        CHECK_MSG(std::find(e.ids.begin(), e.ids.end(), id_ch) == e.ids.end(), word << " must not emit ʧ");
    }
    const auto church = tok.encode(g.text_to_ipa("church"));
    CHECK(std::count(church.ids.begin(), church.ids.end(), tok.id("ʧ")) == 2); // real CH affricates

    const auto boing = tok.encode(g.text_to_ipa("boing"));
    CHECK(KokoroTokenizer::to_kokoro_phonemes(g.text_to_ipa("boing")) == "bˈYŋ");
    CHECK(std::find(boing.ids.begin(), boing.ids.end(), tok.id("Y")) != boing.ids.end());
    const auto drawing = tok.encode(g.text_to_ipa("drawing"));
    CHECK(KokoroTokenizer::to_kokoro_phonemes(g.text_to_ipa("drawing")) == "dɹˈɔɪŋ");
    CHECK(std::find(drawing.ids.begin(), drawing.ids.end(), tok.id("Y")) == drawing.ids.end());
}

TEST_CASE(tokenizer_real_vocab_covers_all_g2p_output) {
    const auto cfg = detail::read_json_file(need_file("kokoro-82m/config.json"));
    const KokoroTokenizer tok(cfg.at("vocab"));
    CHECK(tok.size() == 114);
    CHECK(tok.id("ʧ") == 133 && tok.id("ʤ") == 82 && tok.id("A") == 24 && tok.id("ˈ") == 156 && tok.id("tʃ") == -1);
    // Every ARPAbet phone at every stress level must land in the vocab.
    for (const std::string p : {"AA", "AE", "AH", "AO", "AW", "AY", "EH", "ER", "EY", "IH", "IY", "OW", "OY", "UH", "UW",
                                "B", "CH", "D", "DH", "F", "G", "HH", "JH", "K", "L", "M", "N", "NG", "P", "R", "S", "SH",
                                "T", "TH", "V", "W", "Y", "Z", "ZH"}) {
        for (const std::string s : {"", "0", "1", "2"}) {
            const auto e = tok.encode(g2p::arpabet_to_ipa(p + s));
            CHECK_MSG(e.dropped.empty() && !e.ids.empty(), p << s);
        }
    }
    const auto e = tok.encode(" həlˈoʊ wˈɝld , ");
    CHECK(e.ids == (std::vector<int>{50, 83, 54, 156, 31, 16, 65, 156, 87, 123, 54, 46, 3}));
    const auto bad = tok.encode("a漢b");
    CHECK(bad.ids.size() == 2 && bad.dropped == std::vector<std::string>{"漢"});
}

TEST_CASE(tokenizer_split_prefers_punctuation) {
    weights::json_detail::JsonValue vocab;
    const std::string js = "{\".\":4,\",\":3,\"!\":5,\"?\":6,\";\":1,\":\":2,\" \":16,\"a\":43}";
    vocab = weights::json_detail::Parser(js.data(), js.data() + js.size()).parse_root();
    const KokoroTokenizer tok(vocab);
    const auto ids = tok.encode("aaa. aa, aa aaaa").ids;
    const auto parts = tok.split(ids, 8);
    CHECK(parts.size() == 3);
    CHECK(parts[0] == (std::vector<int>{43, 43, 43, 4}));
    CHECK(parts[1] == (std::vector<int>{43, 43, 3}));
    CHECK(parts[2] == (std::vector<int>{43, 43, 16, 43, 43, 43, 43}));
    size_t total = 0;
    for (const auto& p : tok.split(std::vector<int>(1300, 43), 510)) { CHECK(p.size() <= 510); total += p.size(); }
    CHECK(total == 1300); // hard split without losing tokens
    CHECK_THROWS(tok.split(ids, 0));
    CHECK_THROWS(KokoroTokenizer(vocab, 40)); // id beyond the embedding table
}

// ---------------------------------------------------------------------------
// Silero VAD v6.3 (class name SileroV5Runner retained for API compatibility)
// ---------------------------------------------------------------------------
static_assert(std::is_same_v<vad::SileroVadRunner, vad::SileroV5Runner>);

using Specs = std::vector<std::pair<std::string, std::vector<int64_t>>>;
Specs silero_specs() {
    Specs s;
    for (const auto& t : vad::SileroV5Runner::required_tensors()) s.emplace_back(t.name, t.shape);
    return s;
}

TEST_CASE(silero_ready_only_with_all_tensors) {
    TempDir tmp;
    const std::string path = tmp.path + "/s.safetensors";
    const Specs all = silero_specs();
    CHECK(all.size() == 15);
    write_safetensors(path, all, 0.0f);
    const weights::SafeTensorsFile st(path);
    for (size_t skip = 0; skip < all.size(); ++skip) { // each tensor is individually required
        vad::SileroV5Runner r;
        for (size_t i = 0; i < all.size(); ++i) if (i != skip) r.bind_tensor(st, all[i].first);
        CHECK_MSG(!r.ready(), "ready without " << all[skip].first);
        r.bind_tensor(st, all[skip].first);
        CHECK(r.ready());
    }
    vad::SileroV5Runner r;
    r.load(st);
    CHECK(r.ready());
    const std::vector<float> x(512, 0.25f);
    CHECK(r.infer_frame(x.data(), 512) == 0.5f); // all-zero weights: sigmoid(0)
    r.set_weight("conv2.bias", std::vector<float>(63), {63});
    CHECK(!r.ready());
    r.set_weight("conv2.bias", std::vector<float>(63), {64}); // shape claims more than the data holds
    CHECK(!r.ready());
    r.set_weight("conv2.bias", std::vector<float>(64), {64});
    CHECK(r.ready());

    // A failed load must not disturb the bound weights.
    Specs wrong = all;
    wrong[3].second = {64, 64, 3};
    write_safetensors(tmp.path + "/w.safetensors", wrong, 0.0f);
    CHECK_THROWS(r.load(tmp.path + "/w.safetensors"));
    wrong = all;
    wrong.pop_back();
    write_safetensors(tmp.path + "/m.safetensors", wrong, 0.0f);
    CHECK_THROWS(r.load(tmp.path + "/m.safetensors"));
    CHECK(r.ready() && r.infer_frame(x.data(), 512) == 0.5f);

    vad::SileroV5Config cfg;
    cfg.sample_rate = 8000; // the 16 kHz graph must not claim to serve other rates
    vad::SileroV5Runner r8(cfg);
    r8.load(st);
    CHECK(!r8.ready());
}

TEST_CASE(silero_rejects_non_f32_and_non_finite_tensors) {
    TempDir tmp;
    const auto specs = silero_specs();
    auto make_raw = [&](float fill) {
        std::vector<RawTensor> raw;
        for (const auto& [name, shape] : specs) {
            size_t n = 1;
            for (int64_t d : shape) n *= static_cast<size_t>(d);
            raw.push_back({name, "F32", shape, f32_bytes(std::vector<float>(n, fill))});
        }
        return raw;
    };
    const std::string good_p = tmp.path + "/good.safetensors";
    write_raw_safetensors(good_p, make_raw(0.0f));
    vad::SileroV5Runner r;
    r.load(good_p);
    CHECK(r.ready());

    auto non_f32 = make_raw(0.0f);
    for (auto& t : non_f32) {
        if (t.name == "conv1.bias") {
            t.dtype = "F16"; // 128 F16 elements = 256 bytes (vs 512 F32 bytes)
            t.bytes.assign(128 * 2, 0x3c);
        }
    }
    const std::string f16_p = tmp.path + "/f16.safetensors";
    write_raw_safetensors(f16_p, non_f32);
    const weights::SafeTensorsFile st16(f16_p);
    CHECK_THROWS(r.bind_tensor(st16, "conv1.bias"));
    CHECK_THROWS(r.load(f16_p));
    CHECK(r.ready() && r.infer_frame(std::vector<float>(512, 0.0f).data(), 512) == 0.5f);

    auto nan_w = make_raw(0.0f);
    for (auto& t : nan_w) {
        if (t.name == "conv2.bias") t.bytes = f32_bytes(std::vector<float>(64, std::numeric_limits<float>::quiet_NaN()));
    }
    const std::string nan_p = tmp.path + "/nan.safetensors";
    write_raw_safetensors(nan_p, nan_w);
    const weights::SafeTensorsFile stn(nan_p);
    CHECK_THROWS(r.bind_tensor(stn, "conv2.bias"));
    CHECK_THROWS(r.load(nan_p));
    CHECK(r.ready() && r.infer_frame(std::vector<float>(512, 0.0f).data(), 512) == 0.5f);

    auto inf_w = make_raw(0.0f);
    for (auto& t : inf_w) {
        if (t.name == "final_conv.bias") t.bytes = f32_bytes({std::numeric_limits<float>::infinity()});
    }
    const std::string inf_p = tmp.path + "/inf.safetensors";
    write_raw_safetensors(inf_p, inf_w);
    CHECK_THROWS(r.bind_tensor(weights::SafeTensorsFile(inf_p), "final_conv.bias"));
    CHECK_THROWS(r.load(inf_p));
    CHECK(r.ready());
}

vad::SileroV5Runner real_silero() {
    vad::SileroV5Runner r;
    r.load(need_file("silero-vad-v5/silero_vad_16k.safetensors"));
    return r;
}

// Straight-from-the-definition Silero forward pass in double precision.
std::vector<double> naive_silero(const vad::SileroV5Runner& r, const std::vector<float>& pcm) {
    auto W = [&](const char* n) -> const std::vector<float>& { return *r.weight(n); };
    auto sig = [](double v) { return 1.0 / (1.0 + std::exp(-v)); };
    std::vector<double> h(128, 0.0), c(128, 0.0), out;
    std::vector<float> ctx(64, 0.0f);
    for (size_t pos = 0; pos + 512 <= pcm.size(); pos += 512) {
        std::vector<float> x(ctx);
        x.insert(x.end(), pcm.begin() + static_cast<std::ptrdiff_t>(pos), pcm.begin() + static_cast<std::ptrdiff_t>(pos + 512));
        ctx.assign(x.end() - 64, x.end());
        for (size_t i = 0; i < 64; ++i) x.push_back(x[574 - i]);
        const auto s = naive_conv(x, 1, 640, W("stft_conv.weight"), std::vector<float>(258, 0.0f), 258, 256, 128, 1, 0);
        std::vector<float> a(129 * 4);
        for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<float>(std::hypot(s[i], s[a.size() + i]));
        const size_t ch[] = {129, 128, 64, 64, 128}, st[] = {1, 2, 2, 1};
        size_t len = 4;
        for (size_t l = 0; l < 4; ++l) {
            const std::string p = "conv" + std::to_string(l + 1);
            const auto y = naive_conv(a, ch[l], len, W((p + ".weight").c_str()), W((p + ".bias").c_str()), ch[l + 1], 3, st[l], 1, 1);
            len = y.size() / ch[l + 1];
            a.resize(y.size());
            for (size_t i = 0; i < y.size(); ++i) a[i] = static_cast<float>(std::max(y[i], 0.0));
        }
        CHECK(len == 1 && a.size() == 128);
        std::vector<double> g(512);
        for (size_t k = 0; k < 512; ++k) {
            g[k] = static_cast<double>(W("lstm_cell.bias_ih")[k]) + static_cast<double>(W("lstm_cell.bias_hh")[k]);
            for (size_t i = 0; i < 128; ++i) {
                g[k] += static_cast<double>(W("lstm_cell.weight_ih")[k * 128 + i]) * static_cast<double>(a[i]) +
                        static_cast<double>(W("lstm_cell.weight_hh")[k * 128 + i]) * h[i];
            }
        }
        double logit = static_cast<double>(W("final_conv.bias")[0]);
        for (size_t i = 0; i < 128; ++i) {
            c[i] = sig(g[128 + i]) * c[i] + sig(g[i]) * std::tanh(g[256 + i]);
            h[i] = sig(g[384 + i]) * std::tanh(c[i]);
            logit += static_cast<double>(W("final_conv.weight")[i]) * std::max(h[i], 0.0);
        }
        out.push_back(sig(logit));
    }
    return out;
}

TEST_CASE(silero_real_weights_match_naive_reference) {
    vad::SileroV5Runner r = real_silero();
    std::vector<float> pcm = randn(512 * 12, 0.1f);
    for (size_t i = 0; i < pcm.size(); ++i) pcm[i] += 0.3f * std::sin(0.1178f * static_cast<float>(i));
    const auto want = naive_silero(r, pcm);
    for (size_t f = 0; f < want.size(); ++f) {
        const float p = r.infer_frame(pcm.data() + f * 512, 512);
        CHECK_MSG(std::fabs(static_cast<double>(p) - want[f]) < 1e-4, "frame " << f << ": " << p << " vs " << want[f]);
    }
}

TEST_CASE(silero_real_weights_silence_tone_and_state) {
    vad::SileroV5Runner r = real_silero();
    const std::vector<float> zero(512, 0.0f);
    float quiet = 0.0f;
    for (int i = 0; i < 60; ++i) {
        const float p = r.infer_frame(zero.data(), 512);
        CHECK(std::isfinite(p) && p >= 0.0f && p <= 1.0f);
        quiet = std::max(quiet, p);
    }
    CHECK_MSG(quiet < 0.1f, "silence max " << quiet);

    std::vector<float> tone(512 * 60);
    for (size_t i = 0; i < tone.size(); ++i) tone[i] = 0.5f * std::sin(6.2831853f * 300.0f * static_cast<float>(i % 160) / 16000.0f);
    auto run = [&](vad::SileroV5Runner& v) {
        std::vector<float> s;
        for (size_t i = 0; i < tone.size(); i += 512) s.push_back(v.infer_frame(tone.data() + i, 512));
        return s;
    };
    r.reset_state();
    const auto first = run(r);
    r.reset_state();
    CHECK(run(r) == first); // reset clears context and LSTM state
    float mean = 0.0f;
    for (float v : first) { CHECK(std::isfinite(v) && v >= 0.0f && v <= 1.0f); mean += v / static_cast<float>(first.size()); }
    CHECK_MSG(mean < 0.2f, "a pure tone is not speech, mean " << mean);
    std::cout << "  silence max " << quiet << ", 300 Hz tone mean " << mean << " max " << *std::max_element(first.begin(), first.end()) << "\n";

    // Rejected frames report an error and leave the stream state unchanged.
    r.reset_state();
    std::vector<float> nan_frame(512, 0.0f);
    nan_frame[100] = std::nanf("");
    std::string err;
    CHECK(std::isnan(r.infer_frame(nan_frame.data(), 512, &err)) && !err.empty());
    CHECK(std::isnan(r.infer_frame(tone.data(), 511, &err)) && !err.empty());
    CHECK(std::isnan(r.infer_frame(nullptr, 512, &err)) && !err.empty());
    CHECK(run(r) == first);

    // A copy owns its weights and state.
    auto a = std::make_unique<vad::SileroV5Runner>(r);
    a->reset_state();
    vad::SileroV5Runner b(*a);
    a.reset();
    CHECK(run(b) == first);

    // Copy assignment is transactional and self-contained; self-assignment is a no-op.
    vad::SileroV5Runner self_assign = real_silero();
    self_assign = self_assign;
    self_assign.reset_state();
    CHECK(run(self_assign) == first);
    vad::SileroV5Runner assigned;
    assigned = r;
    assigned.reset_state();
    CHECK(run(assigned) == first);

    // Non-finite pre-sigmoid logit returns NaN with an error and never advances stream state.
    vad::SileroV5Runner ref = real_silero(), broken = real_silero();
    std::vector<float> frame1(512, 0.1f), frame2(512, -0.2f);
    for (size_t i = 0; i < 512; ++i) frame1[i] += 0.3f * std::sin(0.05f * static_cast<float>(i));
    ref.infer_frame(frame1.data(), 512);
    broken.infer_frame(frame1.data(), 512);
    const auto saved_w = *broken.weight("conv1.weight");
    broken.set_weight("conv1.weight", std::vector<float>(saved_w.size(), 3e38f), {128, 129, 3});
    const float bad = broken.infer_frame(frame2.data(), 512, &err);
    CHECK(std::isnan(bad) && !err.empty());
    broken.set_weight("conv1.weight", saved_w, {128, 129, 3});
    CHECK(ref.infer_frame(frame2.data(), 512) == broken.infer_frame(frame2.data(), 512));
}

// ---------------------------------------------------------------------------
// Kokoro-82M
// ---------------------------------------------------------------------------

KokoroTTS& kokoro() {
    static std::unique_ptr<KokoroTTS> m;
    if (!m) {
        need_file("kokoro-82m/kokoro-v1_0.safetensors");
        m = std::make_unique<KokoroTTS>(weights_dir() + "/kokoro-82m");
    }
    return *m;
}

double rms(const std::vector<float>& x) {
    double e = 0.0;
    for (float v : x) e += static_cast<double>(v) * static_cast<double>(v);
    return x.empty() ? 0.0 : std::sqrt(e / static_cast<double>(x.size()));
}

TEST_CASE(kokoro_load_accounts_for_every_tensor) {
    KokoroTTS& m = kokoro();
    CHECK(m.tensors_total() == 548 && m.tensors_used() == 546 && m.weight_norm_pairs() == 89);
    // The BERT pooler is part of the checkpoint but not of the synthesis graph.
    CHECK(m.unused_tensors() == (std::vector<std::string>{"bert.module.pooler.bias", "bert.module.pooler.weight"}));
}

TEST_CASE(kokoro_rejects_bad_input) {
    CHECK_THROWS(KokoroTTS("/nonexistent"));
    KokoroTTS& m = kokoro();
    CHECK_THROWS(m.load_voice("../af_heart"));
    CHECK_THROWS(m.load_voice("no_such_voice"));
    CHECK_THROWS(m.synthesize_ids({}, "af_heart"));
    CHECK_THROWS(m.synthesize_ids(std::vector<int>(511, 43), "af_heart"));
    CHECK_THROWS(m.synthesize_ids({178}, "af_heart"));
    CHECK_THROWS(m.synthesize_ids({-1}, "af_heart"));
    CHECK_THROWS(m.synthesize_ids({0}, "af_heart"));           // id 0 is reserved boundary padding
    CHECK_THROWS(m.synthesize_ids({43, 0, 44}, "af_heart"));
    CHECK_THROWS(m.synthesize_ids({43}, "af_heart", {0.0f, 0}));
    CHECK_THROWS(m.synthesize_ids({43}, "af_heart", {std::nanf(""), 0}));
}

TEST_CASE(kokoro_check_config_rejects_bad_istftnet_geometry) {
    need_file("kokoro-82m/config.json");
    const std::string dir = weights_dir() + "/kokoro-82m";
    std::ifstream f(dir + "/config.json", std::ios::binary);
    const std::string raw((std::istreambuf_iterator<char>(f)), std::istreambuf_iterator<char>());
    auto replace_field = [&](const std::string& text, const std::string& key, const std::string& val) {
        std::string out = text;
        const size_t kp = out.find("\"" + key + "\"");
        CHECK(kp != std::string::npos);
        const size_t colon = out.find(':', kp);
        size_t b = out.find_first_not_of(" \t\n", colon + 1), e = b;
        if (out[b] == '[') {
            int depth = 0;
            do {
                if (out[e] == '[') ++depth;
                else if (out[e] == ']') --depth;
                ++e;
            } while (depth > 0 && e < out.size());
        } else {
            while (e < out.size() && out[e] != ',' && out[e] != '\n' && out[e] != ' ') ++e;
        }
        out.replace(b, e - b, val);
        return out;
    };
    TempDir tmp;
    auto try_cfg = [&](const std::string& text, const std::string& label) {
        std::ofstream(tmp.path + "/config.json") << text;
        CHECK_THROWS_WITH(KokoroTTS(tmp.path), label);
    };
    try_cfg(replace_field(raw, "upsample_initial_channel", "256"), "upsample_initial_channel");
    try_cfg(replace_field(raw, "resblock_dilation_sizes", "[[1,3,5],[1,2,5],[1,3,5]]"), "resblock_dilation_sizes");
    // Sanity: the untouched config passes check_config (fails later on missing safetensors, not config).
    std::ofstream(tmp.path + "/config.json") << raw;
    CHECK_THROWS_WITH(KokoroTTS(tmp.path), "kokoro-v1_0.safetensors");
}

TEST_CASE(kokoro_short_utterance_every_voice) {
    KokoroTTS& m = kokoro();
    std::vector<std::vector<float>> outputs;
    for (const char* voice : {"af_heart", "af_bella", "am_adam"}) {
        const SynthResult r = m.synthesize_ipa("həlˈoʊ wˈɝld.", voice);
        size_t frames = 0;
        for (int d : r.durations) { CHECK(d >= 1); frames += static_cast<size_t>(d); }
        CHECK(r.durations.size() == r.tokens + 2);
        CHECK(r.sample_rate == 24000 && r.samples.size() == frames * KokoroTTS::kSamplesPerFrame);
        CHECK(std::all_of(r.samples.begin(), r.samples.end(), [](float v) { return std::isfinite(v); }));
        CHECK_MSG(r.seconds() > 0.6 && r.seconds() < 3.0, voice << " " << r.seconds() << " s");
        CHECK_MSG(rms(r.samples) > 0.01 && rms(r.samples) < 0.5, voice << " rms " << rms(r.samples));
        outputs.push_back(r.samples);
    }
    for (size_t i = 0; i < outputs.size(); ++i) {
        for (size_t j = i + 1; j < outputs.size(); ++j) {
            CHECK_MSG(outputs[i] != outputs[j], "voice pair " << i << " and " << j << " must differ");
        }
    }
    // Thread cap clamps oversized requests without changing output.
    KokoroOptions big_opt;
    big_opt.threads = 10000;
    KokoroTTS m_big(weights_dir() + "/kokoro-82m", big_opt);
    CHECK(m_big.threads() == 256);
    // The shortest possible input still works.
    CHECK(!m.synthesize_ids({43}, "af_heart").samples.empty());
}

TEST_CASE(kokoro_is_deterministic_and_thread_count_invariant) {
    KokoroTTS& m = kokoro();
    const std::string ipa = "tˈɛst.";
    const SynthResult a = m.synthesize_ipa(ipa, "af_heart");
    CHECK(m.synthesize_ipa(ipa, "af_heart").samples == a.samples);
    KokoroOptions one;
    one.threads = 3;
    KokoroTTS m3(weights_dir() + "/kokoro-82m", one);
    CHECK(m3.threads() == 3);
    CHECK(m3.synthesize_ipa(ipa, "af_heart").samples == a.samples);
    SynthOptions other;
    other.seed = 1;
    const SynthResult b = m.synthesize_ipa(ipa, "af_heart", other);
    CHECK(b.samples.size() == a.samples.size()); // the seed only changes the excitation noise
    CHECK(b.samples != a.samples);
}

TEST_CASE(kokoro_speed_changes_duration) {
    KokoroTTS& m = kokoro();
    SynthOptions slow, fast;
    slow.speed = 0.7f;
    fast.speed = 1.5f;
    const std::string ipa = "ɡˈʊd mˈɔɹnɪŋ.";
    const double s = m.synthesize_ipa(ipa, "af_heart", slow).seconds(), f = m.synthesize_ipa(ipa, "af_heart", fast).seconds();
    CHECK_MSG(s > 1.5 * f, s << " vs " << f);
}

TEST_CASE(kokoro_sinegen_phase_and_source_noise) {
    // Pure SineGen._f02sine math (no weights needed).
    const size_t n = 64;
    std::vector<float> f100(n, 100.0f);
    const auto ph = detail::sine_phase_low(f100.data(), n, 0, 24000, 300.0);
    CHECK_MSG(std::fabs(ph[0][0] - 1.25) < 1e-12, "phase_low[0] h=0 = 1.25 cycles, got " << ph[0][0]);
    const double s0 = std::sin(2.0 * detail::kPi * detail::sine_cycles_at(ph, 0, 0, 300));
    CHECK_MSG(std::fabs(s0 - 1.0) < 1e-9, "100 Hz h=0 first sample sin = " << s0); // 1.000000 vs old 0.026177
    for (size_t t = 300; t + 240 < n * 300 - 300; t += 37) {
        const double p0 = detail::sine_cycles_at(ph, t, 0, 300);
        const double p1 = detail::sine_cycles_at(ph, t + 240, 0, 300);
        CHECK_MSG(std::fabs((p1 - p0) - 1.0) < 1e-10, "100 Hz period = 240 samples");
    }

    // Changing F0: phase advances monotonically and smoothly with no step jumps at 300-sample boundaries.
    std::vector<float> fvar(n);
    for (size_t i = 0; i < n; ++i) fvar[i] = 95.0f + 75.0f * std::sin(0.11f * static_cast<float>(i));
    const auto pv = detail::sine_phase_low(fvar.data(), n, 0, 24000, 300.0);
    // Unclamped interior (pos strictly inside (0, n-1)): pos(t) > 0 for t >= 150 and pos(t) < n-1 for t <= n*300 - 152.
    const size_t t_begin = 150, t_end = n * 300 - 152;
    double prev_dp = detail::sine_cycles_at(pv, t_begin + 1, 0, 300) - detail::sine_cycles_at(pv, t_begin, 0, 300);
    double max_dp_step = 0.0, max_boundary_dp_step = 0.0;
    for (size_t t = t_begin + 1; t < t_end; ++t) {
        const double dp = detail::sine_cycles_at(pv, t + 1, 0, 300) - detail::sine_cycles_at(pv, t, 0, 300);
        CHECK(dp > 0.0 && dp < 0.01); // positive instantaneous frequency, never a phase reset
        const double dstep = std::fabs(dp - prev_dp);
        max_dp_step = std::max(max_dp_step, dstep);
        if ((t % 300) == 0 || (t % 300) == 299) max_boundary_dp_step = std::max(max_boundary_dp_step, dstep);
        prev_dp = dp;
    }
    CHECK_MSG(max_dp_step < 2e-4, "max sample-to-sample phase increment change " << max_dp_step);
    CHECK_MSG(max_boundary_dp_step <= max_dp_step * 1.001 + 1e-12, "no block-boundary phase step jumps");

    CHECK(detail::source_noise_std(true) == 0.003f);
    CHECK(detail::source_noise_std(false) == 0.1f / 3.0f);

    // Direct make_source integration: unvoiced has no sine term; noise std ratio matches 0.003 vs 0.1/3.
    KokoroTTS& m = kokoro();
    const size_t nf = 200;
    detail::Mat f0u(1, nf), f0v(1, nf);
    for (size_t i = 0; i < nf; ++i) { f0u.row(0)[i] = 0.0f; f0v.row(0)[i] = 100.0f; }
    const Mat clean_u = m.make_source(f0u, 7, false), noisy_u = m.make_source(f0u, 7, true);
    const Mat clean_v = m.make_source(f0v, 7, false), noisy_v = m.make_source(f0v, 7, true);
    const size_t len = nf * 300; // make_source upsamples each F0 value by kF0Upsample = 300
    const size_t pad = (clean_u.length() - len) / 2; // reflected STFT margin carried on each side of row 0
    CHECK(len == clean_u.length() - 2 * pad && pad == 10);
    auto std_resid = [&](const Mat& clean, const Mat& noisy) {
        const float* pc = clean.row(0) + pad;
        const float* pn = noisy.row(0) + pad;
        double sum = 0.0, sq = 0.0;
        for (size_t t = 0; t < len; ++t) {
            const double yc = std::clamp(static_cast<double>(pc[t]), -0.999999, 0.999999);
            const double yn = std::clamp(static_cast<double>(pn[t]), -0.999999, 0.999999);
            const double r = std::atanh(yn) - std::atanh(yc);
            sum += r;
            sq += r * r;
        }
        const double mean = sum / len;
        return std::sqrt(std::max(0.0, sq / len - mean * mean));
    };
    // Unvoiced clean output is constant (sine term zeroed), so atanh difference is exact pre-tanh noise.
    for (size_t t = 0; t < len; t += 97) CHECK(std::fabs(clean_u.row(0)[pad + t] - clean_u.row(0)[pad]) < 1e-6f);
    const double su = std_resid(clean_u, noisy_u), sv = std_resid(clean_v, noisy_v);
    CHECK_MSG(su > 1e-4 && sv > 1e-5, "measured noise stds " << su << " " << sv);
    const double ratio = su / sv, expected_ratio = (0.1 / 3.0) / 0.003;
    CHECK_MSG(std::fabs(ratio / expected_ratio - 1.0) < 0.03, "noise std ratio " << ratio << " vs " << expected_ratio);
}

TEST_CASE(kokoro_sentence_is_speech_according_to_silero) {
    // Two independent networks must agree: Kokoro's audio has to register as speech in Silero.
    vad::SileroV5Runner v = real_silero();
    g2p::G2P g;
    g.load_cmudict(need_file("cmudict/cmudict.dict"));
    const SynthResult r = kokoro().synthesize_text(g, "Hello world, this is Arcane Voice.", "af_heart");
    CHECK(r.dropped.empty());
    TempDir tmp;
    write_wav_pcm16(tmp.path + "/a.wav", r.samples, r.sample_rate, 1);
    const WavData wav = read_wav(tmp.path + "/a.wav");
    CHECK(wav.sample_rate == 24000 && wav.channels == 1 && wav.samples.size() == r.samples.size());
    const std::vector<float> pcm = resample_kaiser(wav.samples, 24000, 16000);
    size_t speech = 0, total = 0;
    for (size_t i = 0; i + 512 <= pcm.size(); i += 512, ++total) {
        const float p = v.infer_frame(pcm.data() + i, 512);
        CHECK(std::isfinite(p) && p >= 0.0f && p <= 1.0f);
        speech += p > 0.5f;
    }
    std::cout << "  " << r.seconds() << " s, RTF " << r.timings.total_ms / 1000.0 / r.seconds() << ", " << speech << "/"
              << total << " windows scored as speech\n";
    CHECK(2 * speech > total);
}

TEST_CASE(mat_cache_recycling_and_core_count) {
    CHECK(detail::physical_core_count() >= 1);
    CHECK(detail::default_threads() >= 1 && detail::default_threads() <= 16);

    detail::MatCache cache;
    const float* p1 = nullptr;
    {
        detail::ScopedMatCache guard(cache);
        {
            Mat a(16, 256);
            p1 = a.data();
            for (size_t c = 0; c < 16; ++c) {
                for (size_t t = 0; t < 256; ++t) a.row(c)[t] = 42.0f;
            }
        }
        // Recycled buffer must be reused and have zeroed margins.
        Mat b(16, 256);
        CHECK(b.data() == p1);
        for (size_t c = 0; c < 16; ++c) {
            const float* base = b.data() + c * b.stride();
            for (size_t i = 0; i < detail::kLeft; ++i) CHECK(base[i] == 0.0f);
            for (size_t i = detail::kLeft + 256; i < b.stride(); ++i) CHECK(base[i] == 0.0f);
        }
        // Move assignment must not leak or corrupt the recycled buffer.
        Mat c(16, 256);
        const float* p2 = c.data();
        CHECK(p2 != p1);
        b = std::move(c);
        CHECK(b.data() == p2 && c.data() == nullptr);
        Mat d(16, 256);
        CHECK(d.data() == p1);
    }
    // Outside ScopedMatCache, Mat allocates and frees directly without touching cache.
    Mat outside(16, 256);
    CHECK(outside.data() != nullptr);
    cache.clear();
}

} // namespace

int main() {
    std::cout << "Running " << registry().size() << " Arcane Voice P2D tests (AVX2 runtime="
              << (simd::has_avx2_fma_f16c() ? "yes" : "no") << ")\n";
    size_t passed = 0, failed = 0, skipped = 0;
    for (const auto& t : registry()) {
        try {
            t.fn();
            ++passed;
            std::cout << "[PASS] " << t.name << "\n";
        } catch (const Skip& e) {
            ++skipped;
            std::cout << "[SKIPPED] " << t.name << ": " << e.what() << "\n";
        } catch (const std::exception& e) {
            ++failed;
            std::cout << "[FAIL] " << t.name << ": " << e.what() << "\n";
        }
        std::cout.flush();
    }
    std::cout << "Summary: " << passed << " passed, " << failed << " failed, " << skipped << " skipped, "
              << registry().size() << " total; " << g_checks << " checks\n";
    return failed == 0 ? 0 : 1;
}
