// Copyright (c) 2026 Arcane contributors.
// SPDX-License-Identifier: MIT-0
//
// arcane/tests/test_minimax_h3_dit_m1_gpu.cpp — MiniMax-H3 DiT block 0 on one card.
//
//   synthetic    a small seeded block on the ESIMD kernels against two CPU references: the oracle of video_ops_v0_g0_manifest.json
//                (run_minimax_h3_block_cpu_ref, which shares the block's graph with the card) and an FP32 one written here from the
//                equations, which shares nothing.
//   live-block0  the published block 0 at 19348 tokens, ESIMD GEMMs against the Level Zero 256-GRF GEMMs, in balanced order. There
//                is no CPU reference at this size: agreement of the two arms says nothing about parity with PyTorch.
//
// Links only minimax_h3_dit_tu.cpp, defines no SYCL kernel of its own and reads no environment variables. The card is chosen by PCI
// address before any context exists.
//
// Build (icpx, from the repository root; the TU and this file may be compiled one after the other to save memory):
//   F="-fsycl -std=c++20 -O2 -Wall -Wextra -Werror -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div
//      -foffload-fp32-prec-sqrt -Wno-overriding-option -fsycl-targets=intel_gpu_bmg_g31 -fsycl-device-code-split=per_kernel"
//   I="-Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders -Iarcane/include/kernels/video -Iarcane/src/models"
//   icpx $F $I -c arcane/src/models/minimax_h3_dit_tu.cpp -o OUT/minimax_h3_dit_tu.o
//   icpx $F $I -c arcane/tests/test_minimax_h3_dit_m1_gpu.cpp -o OUT/test_minimax_h3_dit_m1_gpu.o
//   icpx $F OUT/test_minimax_h3_dit_m1_gpu.o OUT/minimax_h3_dit_tu.o -ldl -o OUT/test_minimax_h3_dit_m1_gpu
//
// Usage: see usage_text(). Exit codes: 0 pass, 1 runtime or gate failure, 2 bad command line, 3 no such card.

#include "minimax_h3_dit.hpp"

#if defined(__x86_64__) && !defined(__SYCL_DEVICE_ONLY__)
#include <cpuid.h>
#include <immintrin.h>
#define H3_DIT_TEST_SHA_NI 1
#endif

#include <algorithm>
#include <array>
#include <cerrno>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <memory>
#include <set>
#include <span>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <dlfcn.h>
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#if defined(__FAST_MATH__) || (defined(__FINITE_MATH_ONLY__) && __FINITE_MATH_ONLY__)
#error "build with -fp-model=precise: the NaN and Inf checks need IEEE-754 semantics"
#endif

namespace {

namespace h3 = b70::minimax_h3;
namespace ltx = b70::ltx25;
namespace vid = b70::kernels::video;
namespace fs = std::filesystem;

constexpr const char* kCanonicalBuildFlags =
    "-std=c++20 -O2 -Wall -Wextra -Werror -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt";
constexpr const char* kDefaultCard = "0000:a3:00.0";
// minimax_h3_dit_block_10_tensor in video_ops_v0_g0_manifest.json
constexpr double kRelL2Bound = 0.01, kMaxAbsBound = 0.05;
constexpr uint64_t kHwmCapBytes = 2684354560ULL;        // 2.5 GiB, as test_minimax_h3_m1_gpu.cpp

void require(bool ok, const std::string& msg) {
    if (!ok) throw std::runtime_error(msg);
}
struct CliError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct CardError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

// [host-begin]
// ---------------------------------------------------------------------------------------------------------------------
// SHA-256 in pieces, with the CPU's SHA instructions where it has them: the checkpoint is 40 GB.
// ---------------------------------------------------------------------------------------------------------------------
class Sha256 {
public:
    void update(const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        total_ += n;
        if (used_ > 0) {
            const size_t take = std::min(n, sizeof(tail_) - used_);
            std::memcpy(tail_ + used_, p, take);
            used_ += take;
            p += take;
            n -= take;
            if (used_ < sizeof(tail_)) return;
            compress(tail_, 1);
            used_ = 0;
        }
        compress(p, n / 64);
        used_ = n % 64;
        if (used_ > 0) std::memcpy(tail_, p + n - used_, used_);
    }
    // Ends the message.
    std::string hex() {
        const uint64_t bits = total_ * 8;
        const uint8_t one = 0x80, zeros[64] = {};
        update(&one, 1);
        update(zeros, (120 - used_) % 64);
        uint8_t length[8];
        for (int i = 0; i < 8; ++i) length[i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
        update(length, 8);
        std::string out;
        for (const uint32_t word : h_)
            for (int shift = 28; shift >= 0; shift -= 4) out += "0123456789abcdef"[(word >> shift) & 15u];
        return out;
    }

private:
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u, 0xd807aa98u, 0x12835b01u, 0x243185beu,
        0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u, 0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau,
        0x5cb0a9dcu, 0x76f988dau, 0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u, 0x27b70a85u,
        0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u, 0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u,
        0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u, 0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu,
        0x682e6ff3u, 0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};

    void compress(const uint8_t* p, size_t blocks) {
#ifdef H3_DIT_TEST_SHA_NI
        static const bool fast = [] {
            unsigned a = 0, b = 0, c = 0, d = 0;
            return __get_cpuid_count(7, 0, &a, &b, &c, &d) != 0 && (b >> 29 & 1u) != 0;
        }();
        if (fast) return compress_ni(p, blocks);
#endif
        const auto rotr = [](uint32_t x, int n) { return x >> n | x << (32 - n); };
        for (; blocks > 0; --blocks, p += 64) {
            uint32_t w[64], s[8];
            for (int i = 0; i < 16; ++i)
                w[i] = uint32_t{p[4 * i]} << 24 | uint32_t{p[4 * i + 1]} << 16 | uint32_t{p[4 * i + 2]} << 8 | uint32_t{p[4 * i + 3]};
            for (int i = 16; i < 64; ++i)
                w[i] = w[i - 16] + w[i - 7] + (rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ w[i - 15] >> 3) +
                       (rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ w[i - 2] >> 10);
            std::copy_n(h_, 8, s);
            for (int i = 0; i < 64; ++i) {
                const uint32_t t1 = s[7] + (rotr(s[4], 6) ^ rotr(s[4], 11) ^ rotr(s[4], 25)) + ((s[4] & s[5]) ^ (~s[4] & s[6])) + kK[i] + w[i];
                const uint32_t t2 = (rotr(s[0], 2) ^ rotr(s[0], 13) ^ rotr(s[0], 22)) + ((s[0] & s[1]) ^ (s[0] & s[2]) ^ (s[1] & s[2]));
                std::copy_backward(s, s + 7, s + 8);
                s[4] += t1;
                s[0] = t1 + t2;
            }
            for (int i = 0; i < 8; ++i) h_[i] += s[i];
        }
    }

#ifdef H3_DIT_TEST_SHA_NI
    __attribute__((target("sha,sse4.1,ssse3"))) void compress_ni(const uint8_t* p, size_t blocks) {
        const auto* k = reinterpret_cast<const __m128i*>(kK);
        const __m128i big_endian = _mm_set_epi64x(0x0c0d0e0f08090a0bLL, 0x0405060700010203LL);
        __m128i t = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h_)), 0xB1);
        __m128i cdgh = _mm_shuffle_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(h_ + 4)), 0x1B);
        __m128i abef = _mm_alignr_epi8(t, cdgh, 8);
        cdgh = _mm_blend_epi16(cdgh, t, 0xF0);
        for (; blocks > 0; --blocks, p += 64) {
            const __m128i abef0 = abef, cdgh0 = cdgh;
            __m128i w[4];
            for (int i = 0; i < 16; ++i) {      // four rounds each
                if (i < 4)
                    w[i] = _mm_shuffle_epi8(_mm_loadu_si128(reinterpret_cast<const __m128i*>(p) + i), big_endian);
                else
                    w[i & 3] = _mm_sha256msg2_epu32(_mm_add_epi32(_mm_sha256msg1_epu32(w[i & 3], w[(i + 1) & 3]),
                                                                  _mm_alignr_epi8(w[(i + 3) & 3], w[(i + 2) & 3], 4)),
                                                    w[(i + 3) & 3]);
                const __m128i wk = _mm_add_epi32(w[i & 3], _mm_loadu_si128(k + i));
                cdgh = _mm_sha256rnds2_epu32(cdgh, abef, wk);
                abef = _mm_sha256rnds2_epu32(abef, cdgh, _mm_shuffle_epi32(wk, 0x0E));
            }
            abef = _mm_add_epi32(abef, abef0);
            cdgh = _mm_add_epi32(cdgh, cdgh0);
        }
        t = _mm_shuffle_epi32(abef, 0x1B);
        cdgh = _mm_shuffle_epi32(cdgh, 0xB1);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(h_), _mm_blend_epi16(t, cdgh, 0xF0));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(h_ + 4), _mm_alignr_epi8(cdgh, t, 8));
    }
#endif

    uint32_t h_[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au, 0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    uint8_t tail_[64] = {};
    size_t used_ = 0;
    uint64_t total_ = 0;
};

template <class T>
std::string sha256_of(const std::vector<T>& v) {
    Sha256 s;
    s.update(v.data(), v.size() * sizeof(T));
    return s.hex();
}

// The whole file in 16 MiB reads that leave nothing in the page cache.
std::string sha256_file(const std::string& path) {
    struct Fd {
        int fd;
        ~Fd() {
            if (fd >= 0) ::close(fd);
        }
    } f{::open(path.c_str(), O_RDONLY | O_CLOEXEC)};
    require(f.fd >= 0, "cannot open " + path);
    (void)::posix_fadvise(f.fd, 0, 0, POSIX_FADV_SEQUENTIAL);
    std::vector<std::byte> buf(size_t{16} << 20);
    Sha256 s;
    for (off_t at = 0;;) {
        const ssize_t n = ::pread(f.fd, buf.data(), buf.size(), at);
        if (n < 0 && errno == EINTR) continue;
        require(n >= 0, "cannot read " + path + ": " + std::strerror(errno));
        if (n == 0) return s.hex();
        s.update(buf.data(), static_cast<size_t>(n));
        (void)::posix_fadvise(f.fd, at, n, POSIX_FADV_DONTNEED);
        at += n;
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// JSON
// ---------------------------------------------------------------------------------------------------------------------
std::string quote(const std::string& s) {
    std::string out = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') {
            out += '\\';
            out += c;
        } else if (static_cast<unsigned char>(c) < 0x20u) {
            char buf[8];
            std::snprintf(buf, sizeof(buf), "\\u%04x", static_cast<unsigned>(static_cast<unsigned char>(c)));
            out += buf;
        } else {
            out += c;
        }
    }
    return out + '"';
}
std::string num(double v) {
    if (!std::isfinite(v)) return "null";
    std::ostringstream os;
    os.precision(12);
    os << v;
    return os.str();
}
std::string boolean(bool b) { return b ? "true" : "false"; }

// "key":value pairs of one object, in the order they are added. Values are JSON already.
class Json {
public:
    Json& raw(const std::string& key, const std::string& value) {
        body_ += (body_.empty() ? "" : ",") + quote(key) + ':' + value;
        return *this;
    }
    Json& text(const std::string& key, const std::string& value) { return raw(key, quote(value)); }
    Json& real(const std::string& key, double value) { return raw(key, num(value)); }
    Json& flag(const std::string& key, bool value) { return raw(key, boolean(value)); }
    Json& integer(const std::string& key, uint64_t value) { return raw(key, std::to_string(value)); }
    std::string str() const { return '{' + body_ + '}'; }

private:
    std::string body_;
};

template <class T, class Fn>
std::string json_array(const T& items, Fn&& each) {
    std::string out = "[";
    for (const auto& e : items) out += (out.size() > 1 ? "," : "") + each(e);
    return out + ']';
}

// ---------------------------------------------------------------------------------------------------------------------
// Comparison
// ---------------------------------------------------------------------------------------------------------------------
// nan_count and inf_count are positions where either array has one; rel_l2 and max_abs cover the elements that are finite in both.
struct Diff {
    double rel_l2 = 0.0, max_abs = 0.0;
    uint64_t count = 0, nan_count = 0, inf_count = 0, differing = 0;
    bool zero_reference = false;        // then rel_l2 is 0 for an exact match and null otherwise

    bool within_manifest() const {
        return count > 0 && nan_count == 0 && inf_count == 0 && std::isfinite(rel_l2) && rel_l2 <= kRelL2Bound && max_abs <= kMaxAbsBound;
    }
    std::string json() const {
        return Json().real("rel_l2", rel_l2).real("max_abs", max_abs).integer("nan_count", nan_count).integer("inf_count", inf_count)
            .integer("differing_elements", differing).integer("count", count).flag("zero_reference", zero_reference).str();
    }
};

template <vid::Element T>
Diff compare(const std::vector<uint16_t>& got, const std::vector<T>& want) {
    require(got.size() == want.size() && !got.empty(), "compare: sizes differ or are zero");
    Diff d;
    d.count = got.size();
    double err = 0.0, ref = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        const float a = vid::bf16_to_f32(got[i]), b = vid::load_as_f32(want[i]);
        const bool nan = std::isnan(a) || std::isnan(b), inf = std::isinf(a) || std::isinf(b);
        d.nan_count += nan;
        d.inf_count += inf;
        d.differing += nan || a != b;
        if (nan || inf) continue;
        const double e = double{a} - double{b};
        err += e * e;
        ref += double{b} * double{b};
        d.max_abs = std::max(d.max_abs, std::abs(e));
    }
    // Against an all-zero reference only an exact match passes: an absolute error is never passed off as a relative one.
    d.zero_reference = ref == 0.0;
    d.rel_l2 = !d.zero_reference ? std::sqrt(err / ref) : d.max_abs == 0.0 ? 0.0 : std::numeric_limits<double>::infinity();
    return d;
}

// NaN and Inf of one array alone.
struct NonFinite {
    uint64_t nan = 0, inf = 0;
};
NonFinite non_finite(const std::vector<uint16_t>& v) {
    NonFinite n;
    for (const uint16_t e : v) {
        const float f = vid::bf16_to_f32(e);
        n.nan += std::isnan(f);
        n.inf += std::isinf(f);
    }
    return n;
}

// ---------------------------------------------------------------------------------------------------------------------
// Inputs
// ---------------------------------------------------------------------------------------------------------------------
struct Rng {
    uint64_t state;
    uint64_t next() {
        uint64_t z = (state += 0x9e3779b97f4a7c15ULL);
        z = (z ^ z >> 30) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ z >> 27) * 0x94d049bb133111ebULL;
        return z ^ z >> 31;
    }
    float unit() { return static_cast<float>(static_cast<double>(next() >> 11) * 0x1p-52 - 1.0); }      // [-1, 1)
};

constexpr int kVideo = 0, kText = 1, kAudio = 2;        // the modality axis of the AdaLN table

// One packed sequence: text, then audio left and right, then video frame by frame, as minimax_h3_pipeline.hpp packs it.
struct Fixture {
    std::string description;
    std::vector<float> timesteps;               // {video and text, audio}
    std::vector<int> modality;                  // [tokens]
    std::vector<float> positions;               // [tokens][3]
    std::vector<h3::MiniMaxH3Segment> segments;
    std::vector<uint16_t> x;                    // BF16 [tokens][hidden]

    int tokens() const { return static_cast<int>(modality.size()); }
    float timestep(int token) const { return timesteps[modality[static_cast<size_t>(token)] == kAudio ? 1 : 0]; }
};

// height and width are those of the patched latent.
Fixture make_fixture(int text, int audio_latents, int frames, int height, int width, int hidden, uint64_t seed) {
    Fixture f;
    f.description = std::to_string(text) + " text + 2 x " + std::to_string(audio_latents) + " audio + " + std::to_string(frames) + " x " +
                    std::to_string(height) + " x " + std::to_string(width) + " video rows; x uniform in [-1, 1) rounded to BF16";
    f.timesteps = {0.25f, 0.55f};
    const auto row = [&](int modality, double t, double h, double w) {
        f.modality.push_back(modality);
        for (const double p : {t, h, w}) f.positions.push_back(static_cast<float>(p));
    };
    const double root = std::sqrt(static_cast<double>(height) * width);
    const auto place = [&](int i, int n) { return (0.5 + (i - 0.5 * n) / root) * 32.0; };
    for (int i = 0; i < text; ++i) row(kText, i, 0.0, 0.0);
    for (const int side : {0, width - 1})
        for (int i = 0; i < audio_latents; ++i) row(kAudio, text + i, 0.0, place(side, width));
    double elapsed = 0.0;
    for (int t = 0; t < frames; ++t) {
        for (int h = 0; h < height; ++h)
            for (int w = 0; w < width; ++w) row(kVideo, text + elapsed, place(h, height), place(w, width));
        elapsed += 5.0 / 3.0 * (t % 5 == 0 ? 1 : 4);
    }
    std::vector<int> rows;
    for (const int m : f.modality) rows.push_back((m == kAudio ? 3 : 0) + m);
    f.segments = h3::minimax_h3_segments(rows);
    Rng rng{seed};
    f.x.resize(static_cast<size_t>(f.tokens()) * static_cast<size_t>(hidden));
    for (uint16_t& e : f.x) e = vid::f32_to_bf16(rng.unit());
    return f;
}

std::string fixture_json(const Fixture& f, uint64_t seed) {
    return Json().text("description", f.description).integer("seed", seed).text("x_sha256", sha256_of(f.x))
        .text("positions_sha256", sha256_of(f.positions)).text("modality_sha256", sha256_of(f.modality))
        .raw("timesteps", json_array(f.timesteps, [](float t) { return num(t); }))
        .raw("segments", json_array(f.segments, [](const h3::MiniMaxH3Segment& g) {
            return Json().integer("first", static_cast<uint64_t>(g.first)).integer("count", static_cast<uint64_t>(g.count))
                .integer("adaln_row", static_cast<uint64_t>(g.row)).str();
        })).str();
}

std::string dims_json(const h3::MiniMaxH3DitConfig& c, int tokens) {
    Json j;
    for (const auto& [name, value] : {std::pair{"M", tokens}, std::pair{"hidden", c.hidden}, std::pair{"heads", c.heads}, std::pair{"head_dim", c.head_dim},
                                      std::pair{"inner", c.inner}, std::pair{"ffn", c.ffn}, std::pair{"adaln_table_rows", c.adaln_table_rows}})
        j.integer(name, static_cast<uint64_t>(value));
    const auto gemm = [&](int n, int k) { return '[' + std::to_string(tokens) + ',' + std::to_string(n) + ',' + std::to_string(k) + ']'; };
    return j.raw("gemm_MNK", Json().raw("qkv_proj", gemm(3 * c.inner, c.hidden)).raw("out_proj", gemm(c.hidden, c.inner))
                                 .raw("fc1", gemm(2 * c.ffn, c.hidden)).raw("fc2", gemm(c.hidden, c.ffn)).str()).str();
}

// ---------------------------------------------------------------------------------------------------------------------
// A small random block
// ---------------------------------------------------------------------------------------------------------------------
struct SyntheticBlock {
    h3::MiniMaxH3DitConfig cfg;
    h3::MiniMaxH3BlockWeights w;
    std::vector<h3::MiniMaxH3BlockTensor> tensors;      // in the order of `data`; the slots point into w
    std::deque<std::vector<uint16_t>> data;
    std::vector<float> table;                           // [adaln_table_rows][8]

    explicit SyntheticBlock(uint64_t seed) {
        cfg.hidden = 256;
        cfg.heads = 4;
        cfg.inner = 4 * cfg.head_dim;
        cfg.ffn = 512;
        cfg.blocks = 1;
        cfg.validate();
        Rng rng{seed};
        for (int i = 0; i < cfg.adaln_table_rows * cfg.adaln_rank; ++i) table.push_back(rng.unit());
        tensors = h3::minimax_h3_block_tensors(cfg, w);
        for (const h3::MiniMaxH3BlockTensor& t : tensors) {
            std::vector<uint16_t>& v = data.emplace_back(static_cast<size_t>(t.rows) * static_cast<size_t>(t.cols));
            const float spread = t.vector ? 0.2f : 1.7f / std::sqrt(static_cast<float>(t.cols)), center = t.vector ? 1.0f : 0.0f;
            for (uint16_t& e : v) {
                const uint64_t bits = rng.next();
                // F16: a random sign and mantissa and an exponent that puts the magnitude in [2^-5, 2^-2).
                if (t.f16) e = static_cast<uint16_t>((bits & 0x8000u) | (10u + (bits >> 20) % 3u) << 10 | (bits & 1023u));
                else e = vid::f32_to_bf16(center + spread * rng.unit());
            }
            *t.slot = v.data();
        }
    }
    SyntheticBlock(const SyntheticBlock&) = delete;     // w points into data
    SyntheticBlock& operator=(const SyntheticBlock&) = delete;

    std::string sha256() const {
        Sha256 s;
        s.update(table.data(), table.size() * sizeof(float));
        for (const std::vector<uint16_t>& v : data) s.update(v.data(), v.size() * 2);
        return s.hex();
    }
};

// The block from its equations, in FP32 without any BF16 rounding inside: sums in FP64, every intermediate array in FP32. Shares no
// code with run_minimax_h3_block() or its operations; only the number formats are decoded with the repository's helpers.
class IndependentBlock {
public:
    IndependentBlock(const SyntheticBlock& block, const Fixture& f) : c_(block.cfg), w_(block.w), table_(block.table), f_(f) {}

    std::vector<float> run() const {
        const size_t D = static_cast<size_t>(c_.hidden);
        std::vector<Row> x;
        for (int t = 0; t < f_.tokens(); ++t) {
            Row r;
            for (size_t i = 0; i < D; ++i) r.push_back(vid::bf16_to_f32(f_.x[static_cast<size_t>(t) * D + i]));
            x.push_back(r);
        }
        // Parameters of a token: shift, scale and gate of the attention, then of the MLP.
        const std::vector<Row> attended = attention(modulated(x, w_.norm1, 0));
        add_gated(x, attended, 2);
        std::vector<Row> hidden = modulated(x, w_.norm2, 3);
        for (Row& r : hidden) r = mlp(r);
        add_gated(x, hidden, 5);
        std::vector<float> out;
        for (const Row& r : x) out.insert(out.end(), r.begin(), r.end());
        return out;
    }

private:
    using Row = std::vector<float>;

    static Row product(const uint16_t* w, int outputs, const Row& x) {
        Row y;
        for (int n = 0; n < outputs; ++n, w += x.size()) {
            double s = 0.0;
            for (size_t k = 0; k < x.size(); ++k) s += double{vid::bf16_to_f32(w[k])} * x[k];
            y.push_back(static_cast<float>(s));
        }
        return y;
    }
    static Row rms_norm(Row x, const uint16_t* w) {
        double s = 0.0;
        for (const float e : x) s += double{e} * e;
        const double inv = 1.0 / std::sqrt(s / static_cast<double>(x.size()) + 1e-5);
        for (size_t i = 0; i < x.size(); ++i) x[i] = static_cast<float>(x[i] * inv * vid::bf16_to_f32(w[i]));
        return x;
    }
    // Parameter p of a token: W8 lerp(table, t) + b8 at row [modality][p].
    Row parameter(int token, int p) const {
        const int last = c_.adaln_table_rows - 1, D = c_.hidden;
        const double at = double{f_.timestep(token)} * last;
        const int lo = std::min(static_cast<int>(at), last - 1);
        Row out;
        for (int i = (f_.modality[static_cast<size_t>(token)] * 6 + p) * D, n = 0; n < D; ++i, ++n) {
            double s = h3::f16_to_f32(w_.adaln_b[i]);
            for (int k = 0; k < 8; ++k) {
                const double a = table_[static_cast<size_t>(lo * 8 + k)], b = table_[static_cast<size_t>(lo * 8 + 8 + k)];
                s += double{h3::f16_to_f32(w_.adaln_w[i * 8 + k])} * (a + (b - a) * (at - lo));
            }
            out.push_back(static_cast<float>(s));
        }
        return out;
    }
    std::vector<Row> modulated(const std::vector<Row>& x, const uint16_t* norm, int first) const {
        std::vector<Row> out;
        for (size_t t = 0; t < x.size(); ++t) {
            const Row shift = parameter(static_cast<int>(t), first), scale = parameter(static_cast<int>(t), first + 1);
            Row r = rms_norm(x[t], norm);
            for (size_t i = 0; i < r.size(); ++i) r[i] = r[i] * (1.0f + scale[i]) + shift[i];
            out.push_back(r);
        }
        return out;
    }
    void add_gated(std::vector<Row>& x, const std::vector<Row>& y, int p) const {
        for (size_t t = 0; t < x.size(); ++t) {
            const Row gate = parameter(static_cast<int>(t), p);
            for (size_t i = 0; i < gate.size(); ++i) x[t][i] += gate[i] * y[t][i];
        }
    }
    // Rotates channel pairs (i, i + 48) by the time, height and width angles, 16 frequencies each; channels 96 to 127 stay.
    Row rotated(Row v, size_t token) const {
        const size_t F = static_cast<size_t>(c_.rope_freq_dim), half = 3 * F;
        for (size_t i = 0; i < half; ++i) {
            const double angle = double{f_.positions[token * 3 + i / F]} / std::pow(10000.0, static_cast<double>(i % F) / static_cast<double>(F));
            const double a = v[i], b = v[i + half];
            v[i] = static_cast<float>(a * std::cos(angle) - b * std::sin(angle));
            v[i + half] = static_cast<float>(a * std::sin(angle) + b * std::cos(angle));
        }
        return v;
    }
    std::vector<Row> attention(const std::vector<Row>& x) const {
        const size_t H = static_cast<size_t>(c_.heads), E = static_cast<size_t>(c_.head_dim), M = x.size();
        std::vector<Row> q, k, v;       // [token * heads + head]
        for (size_t t = 0; t < M; ++t) {
            const Row all = product(w_.qkv, 3 * c_.inner, x[t]);
            const auto part = [&](size_t i) {
                const auto at = all.begin() + static_cast<std::ptrdiff_t>(i * E);
                return Row(at, at + static_cast<std::ptrdiff_t>(E));
            };
            for (size_t h = 0; h < H; ++h) {
                q.push_back(rotated(rms_norm(part(h), w_.q_norm), t));
                k.push_back(rotated(rms_norm(part(H + h), w_.k_norm), t));
                v.push_back(part(2 * H + h));
            }
        }
        std::vector<Row> out;
        for (size_t t = 0; t < M; ++t) {
            Row joined;
            for (size_t h = 0; h < H; ++h) {
                std::vector<double> p, acc(E, 0.0);
                for (size_t j = 0; j < M; ++j) {
                    double s = 0.0;
                    for (size_t e = 0; e < E; ++e) s += double{q[t * H + h][e]} * k[j * H + h][e];
                    p.push_back(s / std::sqrt(static_cast<double>(E)));
                }
                const double top = *std::max_element(p.begin(), p.end());
                double sum = 0.0;
                for (double& e : p) sum += e = std::exp(e - top);
                for (size_t j = 0; j < M; ++j)
                    for (size_t e = 0; e < E; ++e) acc[e] += p[j] / sum * v[j * H + h][e];
                joined.insert(joined.end(), acc.begin(), acc.end());
            }
            out.push_back(product(w_.out, c_.hidden, joined));
        }
        return out;
    }
    Row mlp(const Row& x) const {
        const size_t F = static_cast<size_t>(c_.ffn);
        const Row both = product(w_.fc1, 2 * c_.ffn, x);
        Row y;
        for (size_t i = 0; i < F; ++i) y.push_back(both[i] / (1.0f + std::exp(-both[i])) * both[F + i]);     // silu(gate) * value
        return product(w_.fc2, c_.hidden, y);
    }

    const h3::MiniMaxH3DitConfig& c_;
    const h3::MiniMaxH3BlockWeights& w_;
    const std::vector<float>& table_;
    const Fixture& f_;
};

// A new file that is removed again unless keep() is called. Owned from the moment it exists, so no exception leaves it behind.
class TempFile {
public:
    // `name` holds XXXXXX before its last `suffix` characters.
    TempFile(std::string name, int suffix) : path_(std::move(name)), fd_(::mkstemps(path_.data(), suffix)) {
        require(fd_ >= 0, "cannot create a temporary file " + path_ + ": " + std::strerror(errno));
    }
    ~TempFile() {
        if (fd_ >= 0) ::close(fd_);
        if (!kept_) ::unlink(path_.c_str());
    }
    TempFile(const TempFile&) = delete;
    TempFile& operator=(const TempFile&) = delete;

    // Writes everything and closes the file.
    void write(const std::string& bytes) {
        for (size_t done = 0; done < bytes.size();) {
            const ssize_t n = ::write(fd_, bytes.data() + done, bytes.size() - done);
            if (n < 0 && errno == EINTR) continue;
            require(n > 0, "cannot write " + path_);
            done += static_cast<size_t>(n);
        }
        require(::fchmod(fd_, 0644) == 0, "cannot set the mode of " + path_);
        require(::close(std::exchange(fd_, -1)) == 0, "cannot close " + path_);
    }
    void keep() { kept_ = true; }
    const std::string& path() const { return path_; }

private:
    std::string path_;
    int fd_;
    bool kept_ = false;
};

// Writes the block as a checkpoint the runner can load, and removes it again.
class SyntheticCheckpoint {
public:
    explicit SyntheticCheckpoint(const SyntheticBlock& b) {
        std::string header, body;
        const auto add = [&](const std::string& name, const char* dtype, const std::vector<int64_t>& shape, const void* data, size_t bytes) {
            header += (header.empty() ? "" : ",") + quote(name) + ":{\"dtype\":\"" + dtype + "\",\"shape\":" +
                      json_array(shape, [](int64_t d) { return std::to_string(d); }) + ",\"data_offsets\":[" + std::to_string(body.size()) + ',' +
                      std::to_string(body.size() + bytes) + "]}";
            body.append(static_cast<const char*>(data), bytes);
        };
        add(h3::kMiniMaxH3AdalnTableName, "F32", {b.cfg.adaln_table_rows, b.cfg.adaln_rank}, b.table.data(), b.table.size() * sizeof(float));
        for (size_t i = 0; i < b.tensors.size(); ++i)
            add("blocks.0." + b.tensors[i].name, b.tensors[i].f16 ? "F16" : "BF16", b.tensors[i].shape(), b.data[i].data(), b.data[i].size() * 2);
        header = '{' + header + '}';
        header.resize((header.size() + 7) / 8 * 8, ' ');
        std::string file;
        for (int i = 0; i < 8; ++i) file += static_cast<char>(uint64_t{header.size()} >> (8 * i) & 255u);
        file += header + body;
        file_.write(file);
    }
    const std::string& path() const { return file_.path(); }

private:
    TempFile file_{"/tmp/minimax-h3-dit-m1-XXXXXX.safetensors", 12};      // not temp_directory_path(), which reads the environment
};

// 131 tokens: odd, and no multiple of any tile. Every modality and both timesteps occur.
Fixture synthetic_fixture(const h3::MiniMaxH3DitConfig& c, uint64_t seed) { return make_fixture(7, 8, 4, 3, 9, c.hidden, seed); }

// ---------------------------------------------------------------------------------------------------------------------
// The published checkpoint
// ---------------------------------------------------------------------------------------------------------------------
// The one pruned MiniMax-H3 transformer in `dir` or its diffusion_models folder. Anything else is an error, never a guess.
std::string find_transformer(const std::string& dir) {
    require(fs::is_directory(dir), "--model is not a directory: " + dir);
    std::vector<std::string> found;
    for (const fs::path& d : {fs::path(dir), fs::path(dir) / "diffusion_models"}) {
        if (!fs::is_directory(d)) continue;
        for (const fs::directory_entry& e : fs::directory_iterator(d)) {
            if (!e.is_regular_file() || e.path().extension() != ".safetensors") continue;
            const h3::SingleSafetensorsFile file(e.path().string());        // reads the header only
            for (const char* prefix : {"", "diffusion_model.", "model.diffusion_model."})
                if (file.find(std::string(prefix) + h3::kMiniMaxH3AdalnTableName)) {
                    found.push_back(e.path().string());
                    break;
                }
        }
    }
    require(found.size() == 1, dir + " and its diffusion_models folder hold " + std::to_string(found.size()) +
                                   " pruned MiniMax-H3 transformers (a .safetensors file with adaln_t_table), expected exactly one");
    return fs::canonical(found.front()).string();
}

// The SHA-256 the hub reported when `path` was downloaded, or "" when the download left no record.
std::string published_sha256(const std::string& dir, const std::string& path) {
    std::error_code ec;
    const fs::path below = fs::relative(path, fs::canonical(dir), ec);
    if (ec) return {};
    std::ifstream in(fs::path(dir) / ".cache/huggingface/download" / (below.string() + ".metadata"));
    std::string commit, digest;
    if (!std::getline(in, commit) || !std::getline(in, digest)) return {};
    return digest.size() == 64 && digest.find_first_not_of("0123456789abcdef") == std::string::npos ? digest : std::string{};
}

// Name, type, shape, place and digest of every tensor the run loads: block 0 and the shared AdaLN table.
std::string tensors_json(const h3::SingleSafetensorsFile& file, const h3::MiniMaxH3DitConfig& cfg) {
    const std::string prefix = h3::minimax_h3_dit_prefix(file);
    h3::MiniMaxH3BlockWeights unused;
    std::vector<const h3::StTensor*> tensors = h3::bind_minimax_h3_block(file, prefix, 0, h3::minimax_h3_block_tensors(cfg, unused));
    tensors.push_back(&file.require(prefix + h3::kMiniMaxH3AdalnTableName));
    const h3::MiniMaxH3TensorReader reader(file);
    std::vector<std::byte> buf(h3::kMiniMaxH3UploadChunk);
    return json_array(tensors, [&](const h3::StTensor* t) {
        Sha256 s;
        for (uint64_t at = 0; at < t->bytes;) {
            const size_t n = static_cast<size_t>(std::min<uint64_t>(buf.size(), t->bytes - at));
            reader.read(*t, at, buf.data(), n);
            s.update(buf.data(), n);
            at += n;
        }
        return Json().text("name", t->name).text("dtype", std::string(ltx::dtype_name(t->dtype)))
            .raw("shape", json_array(t->shape, [](int64_t d) { return std::to_string(d); })).integer("file_offset", t->offset)
            .integer("bytes", t->bytes).text("sha256", s.hex()).str();
    });
}
// [host-end]

// ---------------------------------------------------------------------------------------------------------------------
// Card
// ---------------------------------------------------------------------------------------------------------------------
std::string pci_bdf_of(const sycl::device& dev) {
    if (dev.get_backend() != sycl::backend::ext_oneapi_level_zero) return {};
    static void* const loader = ::dlopen("libze_loader.so.1", RTLD_NOW | RTLD_LOCAL);      // never closed: the runtime uses it too
    if (!loader) return {};
    using Fn = ze_result_t(ZE_APICALL*)(ze_device_handle_t, ze_pci_ext_properties_t*);
    const auto fn = reinterpret_cast<Fn>(::dlsym(loader, "zeDevicePciGetPropertiesExt"));
    ze_pci_ext_properties_t p{};
    p.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
    if (!fn || fn(sycl::get_native<sycl::backend::ext_oneapi_level_zero>(dev), &p) != ZE_RESULT_SUCCESS) return {};
    char buf[32];
    std::snprintf(buf, sizeof(buf), "%04x:%02x:%02x.%x", p.address.domain, p.address.bus, p.address.device, p.address.function);
    return buf;
}

sycl::device card_at(const std::string& bdf) {
    std::vector<sycl::device> found;
    std::string seen;
    for (const sycl::device& d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        const std::string at = pci_bdf_of(d);
        if (at.empty()) continue;
        seen += ' ' + at;
        if (at == bdf) found.push_back(d);
    }
    if (found.size() != 1)
        throw CardError(std::to_string(found.size()) + " Level Zero GPUs have PCI address " + bdf + ", expected exactly one; visible:" + (seen.empty() ? " none" : seen));
    return found.front();
}

uint64_t free_vram(const sycl::device& d) {
    require(d.has(sycl::aspect::ext_intel_free_memory), "the device does not report free memory (is ZES_ENABLE_SYSMAN=1 set?)");
    return d.get_info<sycl::ext::intel::info::device::free_memory>();
}

uint64_t vmhwm_bytes() {
    std::ifstream in("/proc/self/status");
    std::string line;
    while (std::getline(in, line)) {
        unsigned long long kib = 0;
        if (std::sscanf(line.c_str(), "VmHWM: %llu", &kib) == 1) return uint64_t{kib} * 1024;
    }
    throw std::runtime_error("no VmHWM in /proc/self/status");
}

// ---------------------------------------------------------------------------------------------------------------------
// Report
// ---------------------------------------------------------------------------------------------------------------------
struct Report {
    Json body;
    std::vector<std::pair<std::string, bool>> checks;

    void check(const std::string& name, bool ok) {
        checks.emplace_back(name, ok);
        std::cout << (ok ? "  PASS  " : "  FAIL  ") << name << std::endl;
    }
    bool ok() const {
        return !checks.empty() && std::all_of(checks.begin(), checks.end(), [](const auto& c) { return c.second; });
    }
};

// The card, the runner and x: what both modes need. Members are destroyed in reverse order, so the runner goes before the Level Zero
// GEMMs it points at, and both before the queue. The latch belongs to the caller, who checks it again after the teardown.
// The card copies only to and from host_, never the caller's arrays. After any failed copy, wait or run it may still use the buffers,
// even when a later wait succeeds, so quarantine() leaks them all together with a reference to the queue; the process is about to fail.
class BlockOnCard {
public:
    BlockOnCard(const sycl::device& dev, const std::shared_ptr<ltx::AsyncErrorLatch>& latch, const std::string& path, const h3::MiniMaxH3DitConfig& cfg,
                const Fixture& f, bool with_l0)
        : latch_(latch), queue_(h3::make_minimax_h3_queue(dev, latch_)), fixture_(f), host_(std::make_unique<std::vector<uint16_t>>(f.x)) {
        if (with_l0) require(l0_.init(queue_) && l0_.available(), "the Level Zero 256-GRF GEMMs are unavailable, so there is no second arm");
        h3::MiniMaxH3RunnerOptions options;
        options.async_latch = latch_;
        runner_ = h3::make_minimax_h3_block_runner(queue_, path, 0, 1, {f.tokens(), static_cast<int>(f.timesteps.size()), 0}, cfg, options);
        runner_->set_rope(h3::build_minimax_h3_rope(cfg, f.positions));
        h3::require_minimax_h3_free_vram(queue_, 4 * f.x.size(), uint64_t{1} << 30);
        input_ = {queue_, f.x.size()};
        x_ = {queue_, f.x.size()};
        copy(input_.get(), host_->data(), "MiniMax-H3 input upload");
    }
    ~BlockOnCard() {
        // The runner also quarantines itself when a Level Zero drain fails.
        if (runner_ && runner_->quarantined()) quarantine();
    }
    BlockOnCard(const BlockOnCard&) = delete;
    BlockOnCard& operator=(const BlockOnCard&) = delete;

    struct Pass {
        double ms = 0.0;
        uint64_t l0_launches = 0;
    };
    // One block on a fresh copy of the input. Only the block is timed; run() waits for the card.
    Pass run(bool l0, std::vector<uint16_t>& out) {
        runner_->set_l0_gemm(l0 ? &l0_ : nullptr);
        copy(x_.get(), input_.get(), "MiniMax-H3 input copy");
        const h3::MiniMaxH3BlockInputs in{fixture_.tokens(), x_.get(), fixture_.timesteps, fixture_.segments};
        const uint64_t launches = l0_.launches();
        const auto start = std::chrono::steady_clock::now();
        guarded([&] { runner_->run(in); });
        const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
        guarded([&] { require(!l0_.failed(), "a Level Zero GEMM launch failed"); });
        copy(host_->data(), x_.get(), "MiniMax-H3 block 0");
        out = *host_;
        return {elapsed.count(), l0_.launches() - launches};
    }
    uint64_t device_bytes() const { return runner_->device_bytes() + 4 * fixture_.x.size(); }

private:
    template <class Fn>
    void guarded(Fn&& fn) {
        try {
            fn();
        } catch (...) {
            quarantine();
            throw;
        }
    }
    // One array of x's size, waited for. The handler records asynchronous errors instead of throwing, hence the latch.
    void copy(uint16_t* dst, const uint16_t* src, const char* where) {
        guarded([&] {
            queue_.memcpy(dst, src, fixture_.x.size() * 2);
            queue_.wait_and_throw();
            latch_->throw_if_failed(where);
        });
    }
    void quarantine() noexcept {
        if (!host_) return;                 // done before
        (void)host_.release();
        input_.leak();
        x_.leak();
        if (runner_) runner_->quarantine();
        // Keeps the queue and its context alive. Without memory for the copy only the buffers are kept.
        try {
            (void)new sycl::queue(queue_);
        } catch (...) {
        }
        std::cerr << "test_minimax_h3_dit_m1_gpu: the buffers of a failed copy or run are leaked on purpose\n";
    }

    std::shared_ptr<ltx::AsyncErrorLatch> latch_;
    sycl::queue queue_;
    const Fixture& fixture_;
    std::unique_ptr<std::vector<uint16_t>> host_;       // starts as x, then takes every output
    h3::MiniMaxH3L0Gemm l0_;
    std::unique_ptr<h3::MiniMaxH3BlockRunner> runner_;
    ltx::DevAlloc<uint16_t> input_, x_;
};

// To be called once the card's objects are gone: their teardown can fail too. main() checks the drains and the frees.
void check_teardown(const ltx::AsyncErrorLatch& latch, Report& report) {
    const bool ok = !latch.has_error();
    if (!ok) std::cerr << "  asynchronous SYCL error: " << latch.error_message() << '\n';
    report.check("no_async_error_after_teardown", ok);
}

void run_synthetic(const sycl::device& dev, uint64_t seed, Report& report) {
    const SyntheticBlock block(seed ^ 0xD170ULL);
    const Fixture f = synthetic_fixture(block.cfg, seed ^ 0xD171ULL);

    std::vector<uint16_t> oracle = f.x;
    h3::run_minimax_h3_block_cpu_ref(block.cfg, block.w, {f.tokens(), oracle.data(), f.timesteps, f.segments}, block.table.data(),
                                     h3::build_minimax_h3_rope(block.cfg, f.positions));
    const std::vector<float> independent = IndependentBlock(block, f).run();

    std::vector<uint16_t> first, second;
    uint64_t l0_launches = 0;
    const auto latch = std::make_shared<ltx::AsyncErrorLatch>();
    {
        const SyntheticCheckpoint file(block);
        BlockOnCard card(dev, latch, file.path(), block.cfg, f, false);
        l0_launches += card.run(false, first).l0_launches;
        l0_launches += card.run(false, second).l0_launches;
    }
    check_teardown(*latch, report);
    const Diff against_oracle = compare(first, oracle), against_independent = compare(first, independent);
    const std::string sha = sha256_of(first), repeat = sha256_of(second);
    const NonFinite gpu = non_finite(first);        // of the card's output alone; each comparison has its own counts
    std::cout << "  oracle      " << against_oracle.json() << "\n  independent " << against_independent.json() << '\n';
    report.check("gpu_vs_manifest_oracle", against_oracle.within_manifest());
    report.check("gpu_vs_independent_fp32", against_independent.within_manifest());
    report.check("repeat_sha256_equal", sha == repeat);
    report.body.raw("dims", dims_json(block.cfg, f.tokens())).raw("input_fixture", fixture_json(f, seed ^ 0xD171ULL))
        .integer("weights_seed", seed ^ 0xD170ULL).text("weights_sha256", block.sha256())
        .real("rel_l2", against_independent.rel_l2).real("max_abs", against_independent.max_abs)
        .integer("nan_count", gpu.nan).integer("inf_count", gpu.inf).text("nan_inf_scope", "the first GPU output, each element once")
        .raw("gpu_vs_independent_fp32", against_independent.json()).raw("gpu_vs_manifest_oracle", against_oracle.json())
        .text("manifest_oracle_id", "minimax_h3_types_run_minimax_h3_block_cpu_ref")
        .text("gpu_sha256", sha).text("gpu_repeat_sha256", repeat).text("manifest_oracle_sha256", sha256_of(oracle))
        .text("independent_fp32_sha256", sha256_of(independent)).flag("use_256grf", false).integer("l0_launches", l0_launches)
        .text("scope", "ESIMD kernels only: the Level Zero 256-GRF GEMMs refuse shapes this small, see live-block0");
}

struct Options {
    bool help = false;
    std::string mode, card = kDefaultCard, model, out_json;
    int warmups = 2, reps = 10;
    uint64_t seed = 20261228;
    bool full_file_sha256 = true;
};

void run_live(const sycl::device& dev, const Options& opt, const std::string& path, Report& report) {
    const h3::MiniMaxH3DitConfig cfg;
    Json weights;
    weights.text("path", path).integer("bytes", fs::file_size(path));
    {
        const h3::SingleSafetensorsFile file(path);
        weights.raw("loaded_tensors", tensors_json(file, cfg));
    }
    const std::string published = published_sha256(opt.model, path);
    weights.raw("published_sha256", published.empty() ? "null" : quote(published));
    if (opt.full_file_sha256) {
        std::cout << "  hashing " << path << std::endl;
        const std::string digest = sha256_file(path);
        weights.text("sha256", digest);
        if (!published.empty()) report.check("weight_file_matches_published_sha256", digest == published);
    } else {
        weights.raw("sha256", "null").text("sha256_note", "skipped by --skip-full-file-sha256; loaded_tensors covers every byte this run used");
    }

    // 960 x 544 x 124 frames with 64 text rows.
    const uint64_t input_seed = opt.seed ^ 0xD172ULL;
    const Fixture f = make_fixture(64, 207, 37, 17, 30, cfg.hidden, input_seed);
    require(f.tokens() == 19348, "the fixture does not have 19348 tokens");
    uint64_t expected_l0 = 0;
    for (const auto& [n, k] : {std::pair{3 * cfg.inner, cfg.hidden}, std::pair{cfg.hidden, cfg.inner}, std::pair{2 * cfg.ffn, cfg.hidden}, std::pair{cfg.hidden, cfg.ffn}})
        expected_l0 += b70::video::l0_gemm_shape_ok(f.tokens(), n, k);

    struct Row {
        int pair, position;     // position: 0 ran first in its pair
        bool l0;
        BlockOnCard::Pass pass;
        std::string sha;
    };
    std::vector<Row> warm, timed;
    std::array<std::vector<uint16_t>, 2> first;         // the first output of each arm
    std::vector<uint16_t> out;                          // like every host array of this function, it outlives the card
    const auto latch = std::make_shared<ltx::AsyncErrorLatch>();
    const uint64_t vram_before = free_vram(dev);
    uint64_t vram_loaded = 0, device_bytes = 0;
    {
        BlockOnCard card(dev, latch, path, cfg, f, true);
        device_bytes = card.device_bytes();
        const auto pairs = [&](int count, std::vector<Row>& rows) {
            for (int p = 0; p < count; ++p)
                for (int position = 0; position < 2; ++position) {
                    const bool l0 = (p + position) % 2 == 1;        // ESIMD L0, L0 ESIMD, ...: each arm leads equally often
                    const BlockOnCard::Pass pass = card.run(l0, out);
                    rows.push_back({p, position, l0, pass, sha256_of(out)});
                    if (first[l0].empty()) first[l0] = out;
                }
        };
        pairs(opt.warmups, warm);
        pairs(opt.reps, timed);
        vram_loaded = free_vram(dev);
    }
    check_teardown(*latch, report);
    std::this_thread::sleep_for(std::chrono::milliseconds(200));        // the driver returns the memory after the context is gone
    const uint64_t vram_after = free_vram(dev);
    const double freed = vram_before > vram_loaded && vram_after > vram_loaded
                             ? 100.0 * static_cast<double>(vram_after - vram_loaded) / static_cast<double>(vram_before - vram_loaded)
                             : 0.0;

    const Diff ab = compare(first[1], first[0]);
    const std::array<std::string, 2> sha = {sha256_of(first[0]), sha256_of(first[1])};
    const std::array<NonFinite, 2> bad = {non_finite(first[0]), non_finite(first[1])};
    bool repeats = true, witnessed = expected_l0 > 0;
    std::array<std::vector<double>, 2> ms;
    for (const std::vector<Row>* rows : {&warm, &timed})
        for (const Row& r : *rows) {
            repeats = repeats && r.sha == sha[r.l0];
            witnessed = witnessed && r.pass.l0_launches == (r.l0 ? expected_l0 : 0);
        }
    for (const Row& r : timed) ms[r.l0].push_back(r.pass.ms);
    const auto median = [](std::vector<double> v) {
        std::sort(v.begin(), v.end());
        return (v[v.size() / 2] + v[(v.size() - 1) / 2]) / 2.0;
    };
    const auto arm_json = [&](size_t arm) {
        const std::vector<double>& v = ms[arm];
        double sum = 0.0;
        for (const double e : v) sum += e;
        return Json().flag("use_256grf", arm == 1).text("gemm", arm == 1 ? "Level Zero OpenCL C, 256 GRF" : "SYCL ESIMD, 128 GRF")
            .integer("l0_launches_per_run", arm == 1 ? expected_l0 : 0).text("output_sha256", sha[arm]).integer("nan_count", bad[arm].nan)
            .integer("inf_count", bad[arm].inf).integer("timed_runs", v.size())
            .real("median_ms", median(v)).real("mean_ms", sum / static_cast<double>(v.size())).real("min_ms", *std::min_element(v.begin(), v.end()))
            .real("max_ms", *std::max_element(v.begin(), v.end())).str();
    };
    const auto rows_json = [&](const std::vector<Row>& rows) {
        return json_array(rows, [](const Row& r) {
            return Json().integer("pair", static_cast<uint64_t>(r.pair)).integer("position", static_cast<uint64_t>(r.position))
                .text("arm", r.l0 ? "l0_256grf" : "esimd").flag("use_256grf", r.l0).integer("l0_launches", r.pass.l0_launches).real("ms", r.pass.ms)
                .text("output_sha256", r.sha).str();
        });
    };

    std::cout << "  esimd " << arm_json(0) << "\n  l0    " << arm_json(1) << "\n  a/b   " << ab.json() << '\n';
    report.check("a_b_within_manifest_bounds", ab.within_manifest());
    report.check("every_run_of_an_arm_has_the_same_sha256", repeats);
    report.check("l0_launches_match_the_arm", witnessed);
    report.check("vram_freed_above_95_percent", freed > 95.0);
    report.body.raw("dims", dims_json(cfg, f.tokens())).raw("weights", weights.str()).raw("input_fixture", fixture_json(f, input_seed))
        .real("rel_l2", ab.rel_l2).real("max_abs", ab.max_abs).integer("nan_count", ab.nan_count).integer("inf_count", ab.inf_count)
        .text("nan_inf_scope", "elements where either arm has one, each once; esimd and l0_256grf have the counts of each arm")
        .integer("a_b_differing_elements", ab.differing).flag("a_b_bitwise_equal", ab.differing == 0 && sha[0] == sha[1])
        .raw("esimd", arm_json(0)).raw("l0_256grf", arm_json(1)).real("esimd_over_l0_median_ms", median(ms[0]) / median(ms[1]))
        .text("a_b_order", "pairs alternate esimd,l0 and l0,esimd; both arms use the ESIMD attention")
        .integer("warmup_pairs", static_cast<uint64_t>(opt.warmups)).integer("timed_pairs", static_cast<uint64_t>(opt.reps))
        .raw("warmup_rows", rows_json(warm)).raw("timed_rows", rows_json(timed))
        .text("parity_scope", "A/B equality does NOT imply full PyTorch parity: both arms share the graph, the weights and the attention, and "
                              "neither is compared with PyTorch or with a CPU reference at this size")
        .text("timing_scope", "one process on one card; the lab's rules ask for two fresh runs before a speed verdict")
        .integer("device_bytes", device_bytes).real("vram_freed_percent", freed);
}

// ---------------------------------------------------------------------------------------------------------------------
// Command line
// ---------------------------------------------------------------------------------------------------------------------
std::string usage_text() {
    return "Usage\n"
           "  test_minimax_h3_dit_m1_gpu --mode synthetic [--card 0000:a3:00.0] [--seed N] [--out-json FILE]\n"
           "  test_minimax_h3_dit_m1_gpu --mode live-block0 --model DIR --card BDF [--warmups N] [--reps N] [--seed N]\n"
           "                             [--skip-full-file-sha256] [--out-json FILE]\n"
           "DIR, or DIR/diffusion_models, holds the pruned BF16 transformer. --warmups (2) and --reps (10) count A/B pairs; --reps is\n"
           "even, so that each arm runs first equally often. Hashing the whole weight file reads all 40 GB of it.\n";
}

uint64_t parse_number(const std::string& flag, const std::string& s, uint64_t lo, uint64_t hi) {
    uint64_t v = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v);
    if (s.empty() || r.ec != std::errc() || r.ptr != s.data() + s.size() || v < lo || v > hi)
        throw CliError(flag + " needs an integer from " + std::to_string(lo) + " to " + std::to_string(hi) + ", got '" + s + "'");
    return v;
}

// dddd:bb:dd.f in lowercase hex. A PCI device number has 5 bits and a function number 3.
bool is_canonical_bdf(const std::string& s) {
    const std::string form = "xxxx:xx:Dx.F";
    if (s.size() != form.size()) return false;
    for (size_t i = 0; i < form.size(); ++i) {
        const char c = s[i];
        const bool digit = c >= '0' && c <= '9';
        const bool ok = form[i] == 'x' ? digit || (c >= 'a' && c <= 'f') : form[i] == 'D' ? c == '0' || c == '1' : form[i] == 'F' ? c >= '0' && c <= '7' : c == form[i];
        if (!ok) return false;
    }
    return true;
}

Options parse(int argc, char** argv) {
    Options o;
    std::set<std::string> seen;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (!seen.insert(a).second) throw CliError("duplicate " + a);
        const auto value = [&] {
            if (i + 1 >= argc || argv[i + 1][0] == '\0') throw CliError(a + " needs a value");
            return std::string(argv[++i]);
        };
        if (a == "--help" || a == "-h") o.help = true;
        else if (a == "--mode") o.mode = value();
        else if (a == "--card") o.card = value();
        else if (a == "--model") o.model = value();
        else if (a == "--out-json") o.out_json = value();
        else if (a == "--warmups") o.warmups = static_cast<int>(parse_number(a, value(), 0, 100));
        else if (a == "--reps") o.reps = static_cast<int>(parse_number(a, value(), 2, 1000));
        else if (a == "--seed") o.seed = parse_number(a, value(), 0, UINT64_MAX);
        else if (a == "--skip-full-file-sha256") o.full_file_sha256 = false;
        else throw CliError("unknown argument " + a);
    }
    if (o.help) return o;
    const bool live = o.mode == "live-block0";
    if (!live && o.mode != "synthetic") throw CliError("--mode must be synthetic or live-block0");
    if (live && (!seen.contains("--model") || !seen.contains("--card"))) throw CliError("live-block0 needs --model and --card");
    if (!live)
        for (const char* flag : {"--model", "--warmups", "--reps", "--skip-full-file-sha256"})
            if (seen.contains(flag)) throw CliError(std::string(flag) + " needs --mode live-block0");
    if (o.reps % 2 != 0) throw CliError("--reps must be even, so that each arm runs first equally often");
    if (!is_canonical_bdf(o.card))
        throw CliError("--card needs a lowercase PCI address dddd:bb:dd.f with device 00 to 1f and function 0 to 7, such as " + std::string(kDefaultCard) +
                       ", got '" + o.card + "'");
    if (!o.out_json.empty()) {
        const fs::path p(o.out_json);
        if (p.extension() == ".safetensors" || !p.has_filename() || (fs::exists(p) && !fs::is_regular_file(p)))
            throw CliError("--out-json must name a regular file that is not a checkpoint");
        if (p.has_parent_path() && !fs::is_directory(p.parent_path())) throw CliError("the folder of --out-json does not exist");
    }
    return o;
}

// Through a temporary file, so that no reader sees half a receipt.
void write_receipt(const std::string& path, const std::string& text) {
    if (path.empty()) return;
    TempFile part(path + ".tmp.XXXXXX", 0);
    part.write(text + '\n');
    fs::rename(part.path(), path);      // on failure `part` removes the file
    part.keep();
}

int fail(const Options& o, int code, const std::string& what) {
    std::cerr << "test_minimax_h3_dit_m1_gpu FAIL (exit " << code << "): " << what << '\n';
    try {
        write_receipt(o.out_json, Json().text("mode", o.mode).flag("ok", false).text("requested_bdf", o.card).text("error", what).str());
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
    }
    return code;
}

} // namespace

int main(int argc, char** argv) {
    Options opt;
    try {
        opt = parse(argc, argv);
    } catch (const std::exception& e) {
        std::cerr << "test_minimax_h3_dit_m1_gpu: " << e.what() << '\n' << usage_text();
        return 2;
    }
    if (opt.help) {
        std::cout << usage_text();
        return 0;
    }
    try {
        const bool live = opt.mode == "live-block0";
        const std::string path = live ? find_transformer(opt.model) : std::string{};
        const sycl::device dev = card_at(opt.card);
        const std::string bdf = pci_bdf_of(dev);        // asked again: the receipt names the card that is used, not the one that was wanted
        if (bdf != opt.card) throw CardError("the chosen card now reports PCI address '" + bdf + "', expected " + opt.card);
        Report report;
        report.body.text("mode", opt.mode).text("bdf", bdf).text("device_name", dev.get_info<sycl::info::device::name>())
            .text("driver_version", dev.get_info<sycl::info::device::driver_version>()).text("canonical_build_flags", kCanonicalBuildFlags)
            .real("rel_l2_bound", kRelL2Bound).real("max_abs_bound", kMaxAbsBound);
        const uint64_t teardown_failures = ltx::g_ltx25_drain_or_free_failures.load();
        if (live) run_live(dev, opt, path, report);
        else run_synthetic(dev, opt.seed, report);
        report.check("no_drain_or_free_failure", ltx::g_ltx25_drain_or_free_failures.load() == teardown_failures);
        const uint64_t hwm = vmhwm_bytes();
        report.check("vmhwm_within_2_5_gib", hwm <= kHwmCapBytes);
        report.body.integer("vmhwm_bytes", hwm).flag("ok", report.ok()).raw("checks", json_array(report.checks, [](const auto& c) {
            return Json().text("name", c.first).flag("ok", c.second).str();
        }));
        write_receipt(opt.out_json, report.body.str());
        std::cout << "MINIMAX_H3_DIT_M1_GPU " << (report.ok() ? "PASS" : "FAIL") << " mode=" << opt.mode << " bdf=" << bdf << " vmhwm_bytes=" << hwm << std::endl;
        return report.ok() ? 0 : 1;
    } catch (const CardError& e) {
        return fail(opt, 3, e.what());
    } catch (const std::exception& e) {
        return fail(opt, 1, e.what());
    } catch (...) {
        return fail(opt, 1, "unknown exception");
    }
}
