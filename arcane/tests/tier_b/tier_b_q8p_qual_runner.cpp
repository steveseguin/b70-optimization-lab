// SPDX-License-Identifier: MIT-0 OR Apache-2.0
// Tier B runner for the Q8 planar operations on real weights: accuracy against FP64, bit equality and device time.
// Drives libarcane_tier_b_q8p.so through plain Level Zero. No SYCL header or library is used.
//
//   tier_b_q8p_qual_runner --gguf <path> --zebin <path> --bdf <bdf> [--out-json <path>] [--iters N] [--reps R]
//   tier_b_q8p_qual_runner --check-only --gguf <path> --zebin <path>    fixture and .zebin check, no driver call
//
//   g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -Iarcane/include -o tier_b_q8p_qual_runner
//       arcane/tests/tier_b/tier_b_q8p_qual_runner.cpp -L<dir> -larcane_tier_b_q8p -lze_loader        (one line)
//
// Weights: blk.3.attn_{q,k,v} (Q8_0) and blk.3.attn_norm (F32) of the GGUF, which is only read. Every offset comes from
// its header.
// Timing: Level Zero kernel timestamps, never a host clock. Arms: "imm" is an asynchronous immediate list, "reg" a regular
// list, closed and executed. A burst is a serial chain of --iters calls, each waiting for the event of the one before.
// Tier A, and the unfused baselines, are in tier_a_q8p_qual_runner.cpp; equal output_fnv1a64 values in the two reports
// mean equal bits.
//
// Exit code: 0 all checks passed, 1 a check failed, 2 bad usage or a runtime error, 4 a command list could not be
// drained or an object not destroyed. After 4 the card may still be busy: start nothing else on it.
#ifndef TIER_B_Q8P_HOST_ONLY
#define TIER_B_Q8P_HOST_ONLY
#endif
#include "../../include/kernels/registry/q8_0_planar_v0.hpp"
#include "../../include/tier_b/arcane_tier_b_q8p.h"
#include "../../include/tier_b/tier_b_q8p_kernels.hpp"

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <iterator>
#include <map>
#include <sstream>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace tb = tier_b_q8p;

namespace {

// ==== begin shared block: byte-identical in tier_a_q8p_qual_runner.cpp and tier_b_q8p_qual_runner.cpp ====
namespace planar = b70::kernels::registry::q8_0_planar_v0;
static_assert(std::endian::native == std::endian::little, "GGUF and the planar layout are little-endian");

constexpr uint32_t kRows = 8;        // rows of X; smaller M use a prefix, M = 1 uses each row in turn
constexpr uint32_t kMs[] = {1, 4, 5, 8};       // timed shapes (spec §4.4)
constexpr uint32_t kAllMs[] = {1, 2, 3, 4, 5, 6, 7, 8};  // bit-invariance shapes (spec §2, §3.3)
constexpr uint32_t kShortlist = 512;
constexpr int kSingleSamples = 100;
constexpr int kExitTeardown = 4;
constexpr double kFp16Max = 65504.0;
constexpr double kFloorShare = 0.01;  // max_rel_err_floor divides by max(|ref|, 1% of the RMS of ref), as vk_ikc_runner.c
// Not an oracle bound: it only makes plainly wrong output (bad offset, garbage) fail the run. Bounds are measured here.
constexpr double kGrossRelL2 = 0.01;
constexpr const char* kTensorName[3] = {"blk.3.attn_q.weight", "blk.3.attn_k.weight", "blk.3.attn_v.weight"};
constexpr const char* kGammaName = "blk.3.attn_norm.weight";
constexpr const char* kProjection[3] = {"Q", "K", "V"};

struct Options {
    std::string gguf, zebin, json, bdf;
    int iters = 200, reps = 15;
    bool check_only = false;
};

int positive(const std::string& flag, const std::string& text) {
    char* end = nullptr;
    const long v = std::strtol(text.c_str(), &end, 10);
    if (text.empty() || *end || v < 1 || v > 100000) throw std::invalid_argument(flag + " needs 1..100000");
    return static_cast<int>(v);
}

// ---- GGUF, read-only ---------------------------------------------------------------------------

// Reads the header with pread through a small buffer. The file is opened O_RDONLY and never mapped.
class Gguf {
public:
    struct Tensor {
        std::vector<uint64_t> dims;
        uint32_t type = 0;
        uint64_t offset = 0;  // from data_offset
    };

    explicit Gguf(const std::string& path) : path_(path), fd_{::open(path.c_str(), O_RDONLY | O_CLOEXEC)} {
        struct stat st {};
        if (fd_.v < 0 || ::fstat(fd_.v, &st) != 0 || !S_ISREG(st.st_mode)) throw std::runtime_error("cannot open " + path);
        bytes_ = static_cast<uint64_t>(st.st_size);
        parse();
    }
    uint64_t bytes() const { return bytes_; }
    uint64_t data_offset() const { return data_offset_; }
    float eps() const { return eps_; }
    const std::string& arch() const { return arch_; }
    const Tensor& tensor(const std::string& name) const {
        const auto it = tensors_.find(name);
        if (it == tensors_.end()) throw std::runtime_error("no tensor " + name + " in " + path_);
        return it->second;
    }
    void check_extent(const Tensor& t, uint64_t n) const {
        if (t.offset > bytes_ - data_offset_ || n > bytes_ - data_offset_ - t.offset)
            throw std::runtime_error("a tensor ends past the end of " + path_);
        if (n > (1ull << 32)) throw std::runtime_error("tensor exceeds 4 GiB runner limit in " + path_);
    }
    void load(const Tensor& t, void* to, uint64_t n) const {
        check_extent(t, n);
        read_at(data_offset_ + t.offset, to, n);
    }

private:
    struct Fd {
        int v;
        ~Fd() {
            if (v >= 0) ::close(v);
        }
    };
    [[noreturn]] void bad(const char* what) const { throw std::runtime_error(path_ + ": bad GGUF header: " + what); }
    void read_at(uint64_t at, void* to, uint64_t n) const {
        for (auto* p = static_cast<uint8_t*>(to); n;) {
            const ssize_t got = ::pread(fd_.v, p, n, static_cast<off_t>(at));
            if (got < 0 && errno == EINTR) continue;
            if (got <= 0) throw std::runtime_error("cannot read " + path_);
            p += got;
            at += static_cast<uint64_t>(got);
            n -= static_cast<uint64_t>(got);
        }
    }
    void take(void* to, uint64_t n) {
        for (auto* p = static_cast<uint8_t*>(to); n;) {
            if (at_ < window_at_ || at_ >= window_at_ + window_.size()) {
                if (at_ >= bytes_) bad("it ends too early");
                window_.resize(std::min<uint64_t>(1u << 20, bytes_ - at_));
                read_at(at_, window_.data(), window_.size());
                window_at_ = at_;
            }
            const uint64_t from = at_ - window_at_, step = std::min<uint64_t>(n, window_.size() - from);
            std::memcpy(p, window_.data() + from, step);
            p += step;
            at_ += step;
            n -= step;
        }
    }
    void skip(uint64_t n) {
        if (n > bytes_ - at_) bad("it ends too early");
        at_ += n;
    }
    template <class T>
    T number() {
        T v;
        take(&v, sizeof v);
        return v;
    }
    std::string text() {
        const uint64_t n = number<uint64_t>();
        if (n > 65535) bad("a name is too long");
        std::string s(n, '\0');
        take(s.data(), n);
        return s;
    }
    static uint64_t scalar_bytes(uint32_t type) {
        constexpr uint8_t size[] = {1, 1, 2, 2, 4, 4, 4, 1, 0, 0, 8, 8, 8};
        return type < std::size(size) ? size[type] : 0;
    }
    void skip_value(uint32_t type, int depth) {
        if (type == kString) return skip(number<uint64_t>());
        if (type != kArray) return scalar_bytes(type) ? skip(scalar_bytes(type)) : bad("unknown value type");
        if (depth == 4) bad("arrays are nested too deeply");
        const uint32_t element = number<uint32_t>();
        const uint64_t n = number<uint64_t>();
        if (const uint64_t size = scalar_bytes(element)) {
            if (n > bytes_ / size) bad("an array is too long");
            return skip(n * size);
        }
        for (uint64_t i = 0; i < n; ++i) skip_value(element, depth + 1);
    }
    void parse() {
        if (number<uint32_t>() != 0x46554747u) bad("no GGUF magic");
        const uint32_t version = number<uint32_t>();
        if (version != 2 && version != 3) bad("unsupported version");
        const uint64_t n_tensors = number<uint64_t>(), n_values = number<uint64_t>();
        uint64_t alignment = 32;
        std::map<std::string, float> eps;
        const std::string eps_key = ".attention.layer_norm_rms_epsilon";
        for (uint64_t i = 0; i < n_values; ++i) {
            const std::string key = text();
            const uint32_t type = number<uint32_t>();
            if (key == "general.architecture" && type == kString) arch_ = text();
            else if (key == "general.alignment" && type == kU32) alignment = number<uint32_t>();
            else if (key.ends_with(eps_key) && type == kF32) eps[key] = number<float>();
            else skip_value(type, 0);
        }
        if (alignment == 0 || alignment % 8 || (alignment & (alignment - 1)) != 0) bad("bad alignment");
        const auto it = eps.find(arch_ + eps_key);
        if (it == eps.end()) bad("no RMS norm epsilon for its architecture");
        eps_ = it->second;
        if (!std::isfinite(eps_) || eps_ <= 0.0f) bad("invalid RMS norm epsilon");
        for (uint64_t i = 0; i < n_tensors; ++i) {
            const std::string name = text();
            Tensor t;
            const uint32_t rank = number<uint32_t>();
            if (rank > 4) bad("a tensor has more than 4 dimensions");
            for (uint32_t d = 0; d < rank; ++d) t.dims.push_back(number<uint64_t>());
            t.type = number<uint32_t>();
            t.offset = number<uint64_t>();
            if (t.offset % alignment) bad("a tensor is misaligned");
            if (!tensors_.emplace(name, t).second) bad("a tensor is listed twice");
        }
        data_offset_ = (at_ + alignment - 1) / alignment * alignment;
        if (data_offset_ > bytes_) bad("no tensor data");
    }

    static constexpr uint32_t kU32 = 4, kF32 = 6, kString = 8, kArray = 9;
    std::string path_, arch_;
    Fd fd_;
    uint64_t bytes_ = 0, at_ = 0, window_at_ = 0, data_offset_ = 0;
    std::vector<uint8_t> window_;
    float eps_ = 0;
    std::map<std::string, Tensor> tensors_;
};

// ---- fixture -----------------------------------------------------------------------------------

uint64_t fnv1a64(const void* data, size_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (size_t i = 0; i < n; ++i) h = (h ^ static_cast<const uint8_t*>(data)[i]) * 0x100000001b3ull;
    return h;
}
// By bits, so that no floating-point mode of the compiler can remove the test.
bool finite_bits(float v) { return (std::bit_cast<uint32_t>(v) & 0x7f800000u) != 0x7f800000u; }

double fp16_to_double(uint16_t h) {
    const int exponent = (h >> 10) & 31, mantissa = h & 0x3ff;
    if (exponent == 31) throw std::runtime_error("a weight scale is not finite");
    const double v = exponent ? std::ldexp(1024 + mantissa, exponent - 25) : std::ldexp(mantissa, -24);
    return h & 0x8000 ? -v : v;
}

uint64_t splitmix(uint64_t v) {
    v += 0x9e3779b97f4a7c15ull;
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
    return v ^ (v >> 31);
}
// Mean 0, standard deviation 1, |v| < 6: the sum of 12 uniform 24-bit numbers. Integers up to one exact scaling, so both
// runners get the same bits from any compiler and maths library.
float unit_normal(uint64_t seed, uint64_t i) {
    int64_t sum = 0;
    for (uint64_t j = 0; j < 6; ++j) {
        const uint64_t h = splitmix(splitmix(seed) + i * 6 + j);
        sum += static_cast<int64_t>((h & 0xffffffu) + (h >> 40));
    }
    return static_cast<float>(static_cast<double>(2 * sum - 12 * 0xffffffll) * 0x1p-25);
}

struct Domain {
    const char* name;
    uint64_t seed;
    int spikes = 0;           // values of exactly +-16.0
    std::vector<float> x;     // [kRows][k]
    std::vector<double> gemm_ref[3], fused_ref[3];  // FP64, [kRows][n]
    double max_abs_x = 0, max_abs_normalized = 0;
    size_t saturated = 0;     // values beyond +-65504 that would be clamped before the DPAS, both operations. Must be 0.
};

struct Fixture {
    uint32_t k = 0, n[3] = {};
    float eps = 0;
    std::string arch;
    uint64_t file_bytes = 0, data_offset = 0, tensor_offset[4] = {}, tensor_hash[4] = {};
    std::vector<uint8_t> w[3];  // planar
    std::vector<float> gamma;
    std::vector<Domain> domains;
};

// y[m][n] = sum over blocks b of d[n][b] * sum over i of q[n][32b+i] * x[m][32b+i] in FP64, from the GGUF blocks and not
// from the planar copy, so an error of the packer or of the scale offset shows up in the result.
std::vector<double> project_fp64(const std::vector<uint8_t>& blocks, uint32_t n, uint32_t k, const std::vector<double>& x) {
    std::vector<double> y(size_t{kRows} * n);
    const uint8_t* block = blocks.data();
    for (uint32_t row = 0; row < n; ++row)
        for (uint32_t b = 0; b < k / 32; ++b, block += planar::kBlockBytes) {
            uint16_t h;
            std::memcpy(&h, block, 2);
            const double d = fp16_to_double(h);
            double q[32];
            for (int i = 0; i < 32; ++i) q[i] = static_cast<int8_t>(block[2 + i]);
            for (uint32_t m = 0; m < kRows; ++m) {
                const double* xb = x.data() + size_t{m} * k + size_t{b} * 32;
                double dot = 0;
                for (int i = 0; i < 32; ++i) dot += q[i] * xb[i];
                y[size_t{m} * n + row] += d * dot;
            }
        }
    return y;
}

Fixture load_fixture(const std::string& path) {
    const Gguf file(path);
    Fixture f;
    f.arch = file.arch();
    f.eps = file.eps();
    f.file_bytes = file.bytes();
    f.data_offset = file.data_offset();
    std::vector<uint8_t> blocks[3];
    for (int t = 0; t < 3; ++t) {
        const Gguf::Tensor& info = file.tensor(kTensorName[t]);
        if (info.type != planar::kGgmlQ80 || info.dims.size() != 2 || info.dims[0] > (1u << 22) || info.dims[0] % 256 ||
            info.dims[1] < 16 || info.dims[1] > (1u << 24) || info.dims[1] % 16 || (t && info.dims[0] != f.k))
            throw std::runtime_error(std::string(kTensorName[t]) + " is not a Q8_0 matrix of a supported shape");
        f.k = static_cast<uint32_t>(info.dims[0]);
        f.n[t] = static_cast<uint32_t>(info.dims[1]);
        size_t bytes = 0;
        if (!planar::packed_bytes(static_cast<int>(f.n[t]), static_cast<int>(f.k), bytes))
            throw std::runtime_error("bad weight shape");
        file.check_extent(info, bytes);
        blocks[t].resize(bytes);
        file.load(info, blocks[t].data(), bytes);
        f.w[t].resize(bytes);
        if (!planar::pack_q8_0_to_planar(blocks[t].data(), f.w[t].data(), static_cast<int>(f.n[t]), static_cast<int>(f.k)))
            throw std::runtime_error("the planar packer refused a weight");
        f.tensor_offset[t] = info.offset;
        f.tensor_hash[t] = fnv1a64(blocks[t].data(), bytes);
    }
    if (f.n[0] <= kShortlist) throw std::runtime_error("the Q weight has too few rows for the shortlist check");
    const Gguf::Tensor& norm = file.tensor(kGammaName);
    if (norm.type != 0 || norm.dims != std::vector<uint64_t>{f.k})
        throw std::runtime_error(std::string(kGammaName) + " is not an F32 vector of K values");
    file.check_extent(norm, uint64_t{f.k} * sizeof(float));
    f.gamma.resize(f.k);
    file.load(norm, f.gamma.data(), f.k * sizeof(float));
    f.tensor_offset[3] = norm.offset;
    f.tensor_hash[3] = fnv1a64(f.gamma.data(), f.k * sizeof(float));
    for (const float g : f.gamma)
        if (!finite_bits(g)) throw std::runtime_error("the norm weight is not finite");

    for (const bool outliers : {false, true}) {
        Domain d{outliers ? "prng_outlier_pm16" : "prng_std1", outliers ? 20261230ull : 20261229ull, 0, {}, {}, {}, 0, 0, 0};
        d.x.resize(size_t{kRows} * f.k);
        for (size_t i = 0; i < d.x.size(); ++i) d.x[i] = unit_normal(d.seed, i);
        // 16 spikes per row, one in each sixteenth of it, the first and the last column included.
        for (uint32_t m = 0; outliers && m < kRows; ++m)
            for (uint32_t j = 0; j < 16; ++j, ++d.spikes) {
                const uint32_t part = f.k / 16, inside = static_cast<uint32_t>(splitmix(d.seed ^ (m * 16 + j)) % part);
                const uint32_t col = j == 0 ? 0 : j == 15 ? f.k - 1 : j * part + inside;
                d.x[size_t{m} * f.k + col] = (m + j) % 2 ? -16.0f : 16.0f;
            }
        std::vector<double> x(d.x.begin(), d.x.end()), normalized(x.size());
        for (uint32_t m = 0; m < kRows; ++m) {
            const double* row = x.data() + size_t{m} * f.k;
            double sum = 0;
            for (uint32_t c = 0; c < f.k; ++c) sum += row[c] * row[c];
            const double inv = 1.0 / std::sqrt(sum / f.k + double{f.eps});
            for (uint32_t c = 0; c < f.k; ++c) normalized[size_t{m} * f.k + c] = row[c] * inv * f.gamma[c];
        }
        for (size_t i = 0; i < x.size(); ++i) {
            d.max_abs_x = std::max(d.max_abs_x, std::abs(x[i]));
            d.max_abs_normalized = std::max(d.max_abs_normalized, std::abs(normalized[i]));
            d.saturated += (std::abs(x[i]) > kFp16Max) + (std::abs(normalized[i]) > kFp16Max);
        }
        for (int t = 0; t < 3; ++t) {
            d.gemm_ref[t] = project_fp64(blocks[t], f.n[t], f.k, x);
            d.fused_ref[t] = project_fp64(blocks[t], f.n[t], f.k, normalized);
        }
        f.domains.push_back(std::move(d));
    }
    return f;
}

// ---- accuracy and bit equality -------------------------------------------------------------------

using Floats = std::vector<float>;
using Qkv = std::array<Floats, 3>;

struct Accuracy {
    std::string op;
    const char* projection;
    const char* domain;
    uint32_t m, n;
    double max_abs = 0, rel_l2 = 0, max_rel_err_floor = 0, floor = 0, ref_rms = 0, ref_max_abs = 0;
    size_t nonfinite = 0;
    uint64_t hash = 0;  // equal hashes in both runners' reports: the tiers gave the same bits
};
Accuracy accuracy(std::string op, int t, const Domain& d, uint32_t m, const Floats& got, const std::vector<double>& ref) {
    Accuracy a{std::move(op), kProjection[t], d.name, m, static_cast<uint32_t>(got.size() / m)};
    if (got.size() > ref.size()) throw std::logic_error("no reference for this many rows");
    double err2 = 0, ref2 = 0;
    for (size_t i = 0; i < got.size(); ++i) ref2 += ref[i] * ref[i];
    a.ref_rms = std::sqrt(ref2 / static_cast<double>(got.size()));
    a.floor = kFloorShare * a.ref_rms;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!finite_bits(got[i])) {
            ++a.nonfinite;
            continue;
        }
        const double err = std::abs(double{got[i]} - ref[i]);
        err2 += err * err;
        a.max_abs = std::max(a.max_abs, err);
        a.max_rel_err_floor = std::max(a.max_rel_err_floor, err / std::max(std::abs(ref[i]), a.floor));
        a.ref_max_abs = std::max(a.ref_max_abs, std::abs(ref[i]));
    }
    a.rel_l2 = std::sqrt(err2 / ref2);
    a.hash = fnv1a64(got.data(), got.size() * sizeof(float));
    return a;
}

struct BitCheck {
    std::string name;
    size_t values = 0, mismatches = 0;
};
// Compares columns [0, cols) of `rows` rows of two matrices with their own row lengths.
BitCheck same_bits(std::string name, const float* a, size_t a_row, const float* b, size_t b_row, size_t rows, size_t cols) {
    BitCheck c{std::move(name), rows * cols};
    for (size_t r = 0; r < rows; ++r) {
        const float *pa = a + r * a_row, *pb = b + r * b_row;
        if (std::memcmp(pa, pb, cols * sizeof(float)) == 0) continue;
        for (size_t i = 0; i < cols; ++i) c.mismatches += std::memcmp(pa + i, pb + i, sizeof(float)) != 0;
    }
    return c;
}
BitCheck same_bits(std::string name, const Floats& a, const Floats& b) {
    if (a.size() != b.size()) throw std::logic_error("comparing outputs of different sizes");
    return same_bits(std::move(name), a.data(), a.size(), b.data(), b.size(), 1, a.size());
}

struct Series {
    std::vector<double> samples;  // microseconds per call
    double median() const {
        if (samples.empty()) throw std::logic_error("median of nothing");
        std::vector<double> v = samples;
        std::sort(v.begin(), v.end());
        const size_t h = v.size() / 2;
        return v.size() % 2 ? v[h] : 0.5 * (v[h - 1] + v[h]);
    }
    double mean() const {
        double sum = 0;
        for (const double v : samples) sum += v;
        return sum / static_cast<double>(samples.size());
    }
};
// span: first kernel start to last kernel end, divided by the calls in it. kernel: the sum of the kernels' own durations
// per call, without the gaps between them. Both from device timestamps.
struct Timing {
    std::string op, arm, path;
    uint32_t m = 0, launches = 0;  // launches per call, counted
    Series single_span, single_kernel, burst_span, burst_kernel;
};

struct Report {
    std::vector<Accuracy> accuracy;
    std::vector<BitCheck> bits;
    std::vector<Timing> timings;
};

// Engine: load_x(x); gemm(t, n, m, row) runs q8_planar_gemm on rows [row, row + m) of x with the first n rows of weight t;
// fused(m, row) runs rms_norm_q8_planar_qkv. Both return host copies and overwrite the outputs with NaN first, so a launch
// that did not run cannot pass.
template <class Engine>
void qualify(Engine& e, const Fixture& f, Report& r) {
    const auto label = [](const std::string& op, const char* domain, const std::string& what) {
        return op + " " + domain + " " + what;
    };
    for (const Domain& d : f.domains) {
        e.load_x(d.x);
        const auto invariance = [&](const std::string& op, uint32_t n, const Floats (&by_m)[8], const Floats& singles) {
            for (size_t i = 1; i < 8; ++i)
                r.bits.push_back(same_bits(label(op, d.name, "M=1 rows vs M=" + std::to_string(kAllMs[i])), singles.data(), n,
                                           by_m[i].data(), n, kAllMs[i], n));
        };
        const auto append = [](Floats& to, const Floats& row) { to.insert(to.end(), row.begin(), row.end()); };

        for (int t = 0; t < 3; ++t) {
            Floats by_m[8], singles;
            for (size_t i = 1; i < 8; ++i) by_m[i] = e.gemm(t, f.n[t], kAllMs[i], 0);
            for (uint32_t row = 0; row < kRows; ++row) append(singles, e.gemm(t, f.n[t], 1, row));
            invariance(std::string("q8_planar_gemm ") + kProjection[t], f.n[t], by_m, singles);
            r.accuracy.push_back(accuracy("q8_planar_gemm", t, d, kRows, by_m[7], d.gemm_ref[t]));
            for (size_t i = 0; t == 0 && i < 8; ++i) {
                const Floats head = e.gemm(t, kShortlist, kAllMs[i], 0);
                r.bits.push_back(same_bits(label("q8_planar_gemm Q", d.name, "shortlist N=512 vs full head, M=" + std::to_string(kAllMs[i])),
                                           head.data(), kShortlist, i ? by_m[i].data() : singles.data(), f.n[t], kAllMs[i], kShortlist));
            }
        }
        Floats by_m[3][8], singles[3];
        for (size_t i = 1; i < 8; ++i) {
            Qkv y = e.fused(kAllMs[i], 0);
            for (int t = 0; t < 3; ++t) by_m[t][i] = std::move(y[t]);
        }
        for (uint32_t row = 0; row < kRows; ++row) {
            const Qkv y = e.fused(1, row);
            for (int t = 0; t < 3; ++t) append(singles[t], y[t]);
        }
        for (int t = 0; t < 3; ++t) {
            invariance(std::string("rms_norm_q8_planar_qkv ") + kProjection[t], f.n[t], by_m[t], singles[t]);
            r.accuracy.push_back(accuracy("rms_norm_q8_planar_qkv", t, d, kRows, by_m[t][7], d.fused_ref[t]));
        }
    }
}

// ---- report ------------------------------------------------------------------------------------

std::string quoted(const std::string& s) {
    std::string r = "\"";
    for (const char c : s) {
        if (c == '"' || c == '\\') r += '\\';
        r += static_cast<unsigned char>(c) < 0x20 ? ' ' : c;
    }
    return r + '"';
}
const char* flag(bool b) { return b ? "true" : "false"; }
std::string hex(uint64_t v) {
    char s[24];
    std::snprintf(s, sizeof s, "\"%016llx\"", static_cast<unsigned long long>(v));
    return s;
}
// All digits of a double. JSON has no infinity or NaN.
std::string exact(double v) {
    if ((std::bit_cast<uint64_t>(v) >> 52 & 0x7ff) == 0x7ff) return "null";
    char s[40];
    std::snprintf(s, sizeof s, "%.17g", v);
    return s;
}
template <class Range, class Print>
std::string joined(const Range& range, const char* separator, Print&& print) {
    std::string s;
    for (const auto& v : range) s += (s.empty() ? "" : separator) + print(v);
    return s;
}
std::string to_json(const Series& s) {
    return "{\"median_us\": " + exact(s.median()) + ", \"mean_us\": " + exact(s.mean()) + ", \"samples_us\": [" +
           joined(s.samples, ", ", [](double v) { return exact(v); }) + "]}";
}

bool numbers_ok(const Fixture& f, const Report& r) {
    bool ok = !r.accuracy.empty() && !r.bits.empty() && !r.timings.empty();
    for (const Domain& d : f.domains) ok &= d.saturated == 0;
    for (const Accuracy& a : r.accuracy) ok &= a.nonfinite == 0 && a.rel_l2 < kGrossRelL2;
    for (const BitCheck& b : r.bits) ok &= b.values != 0 && b.mismatches == 0;
    return ok;
}

// `header`: the runner's own fields, each followed by ",\n".
std::string to_json(const Options& o, const Fixture& f, const Report& r, bool ok, bool torn_down, const std::string& header) {
    std::ostringstream js;
    js << "{\n  \"schema\": \"ikc2a_q8p_qual_v1\", \"ok\": " << flag(ok) << ", \"teardown_ok\": " << flag(torn_down) << ",\n"
       << header << "  \"bdf\": " << quoted(o.bdf) << ", \"iters\": " << o.iters << ", \"reps\": " << o.reps
       << ", \"single_samples\": " << kSingleSamples << ",\n  \"gguf\": {\"path\": " << quoted(o.gguf)
       << ", \"bytes\": " << f.file_bytes << ", \"file_sha256_checked_here\": false, \"architecture\": " << quoted(f.arch)
       << ", \"data_offset\": " << f.data_offset << ", \"rms_eps\": " << exact(f.eps) << ",\n    \"tensors\": [";
    for (int t = 0; t < 4; ++t)
        js << (t ? "," : "") << "\n      {\"name\": " << quoted(t < 3 ? kTensorName[t] : kGammaName) << ", \"k\": " << f.k
           << ", \"rows\": " << (t < 3 ? f.n[t] : 1) << ", \"offset\": " << f.tensor_offset[t]
           << ", \"fnv1a64\": " << hex(f.tensor_hash[t]) << "}";
    js << "\n    ]},\n  \"domains\": [\n    " << joined(f.domains, ",\n    ", [](const Domain& d) {
        return "{\"name\": " + quoted(d.name) + ", \"generator\": \"splitmix64, sum of 12 uniforms, std 1\", \"seed\": " +
               std::to_string(d.seed) + ", \"rows\": " + std::to_string(kRows) + ", \"spikes_pm16\": " + std::to_string(d.spikes) +
               ", \"max_abs_x\": " + exact(d.max_abs_x) + ", \"max_abs_normalized_x\": " + exact(d.max_abs_normalized) +
               ", \"values_beyond_65504\": " + std::to_string(d.saturated) + "}";
    });
    js << "\n  ],\n  \"accuracy_reference\": \"FP64 from the GGUF Q8_0 blocks, no intermediate rounding\", \"rel_err_floor\": "
          "\"1% of the RMS of the reference\", \"gross_rel_l2_limit\": " << exact(kGrossRelL2) << ",\n  \"accuracy\": [\n    "
       << joined(r.accuracy, ",\n    ", [](const Accuracy& a) {
              return "{\"op\": " + quoted(a.op) + ", \"projection\": \"" + a.projection + "\", \"domain\": " + quoted(a.domain) +
                     ", \"m\": " + std::to_string(a.m) + ", \"n\": " + std::to_string(a.n) + ", \"max_abs\": " + exact(a.max_abs) +
                     ", \"rel_l2\": " + exact(a.rel_l2) + ", \"max_rel_err_floor\": " + exact(a.max_rel_err_floor) +
                     ", \"floor\": " + exact(a.floor) + ", \"ref_rms\": " + exact(a.ref_rms) + ", \"ref_max_abs\": " +
                     exact(a.ref_max_abs) + ", \"nonfinite\": " + std::to_string(a.nonfinite) + ", \"output_fnv1a64\": " + hex(a.hash) + "}";
          });
    // Largest measured error of each operation and projection over both domains: the numbers for oracles_v0.json.
    std::vector<Accuracy> worst;
    for (const Accuracy& a : r.accuracy) {
        auto it = std::find_if(worst.begin(), worst.end(), [&](const Accuracy& w) {
            return w.op == a.op && std::strcmp(w.projection, a.projection) == 0;
        });
        if (it == worst.end()) it = worst.insert(it, a);
        it->max_abs = std::max(it->max_abs, a.max_abs);
        it->rel_l2 = std::max(it->rel_l2, a.rel_l2);
        it->max_rel_err_floor = std::max(it->max_rel_err_floor, a.max_rel_err_floor);
    }
    js << "\n  ],\n  \"measured_max_over_domains\": [\n    " << joined(worst, ",\n    ", [](const Accuracy& a) {
        return "{\"op\": " + quoted(a.op) + ", \"projection\": \"" + a.projection + "\", \"max_abs\": " + exact(a.max_abs) +
               ", \"rel_l2\": " + exact(a.rel_l2) + ", \"max_rel_err_floor\": " + exact(a.max_rel_err_floor) + "}";
    });
    js << "\n  ],\n  \"bit_checks\": [\n    " << joined(r.bits, ",\n    ", [](const BitCheck& b) {
        return "{\"check\": " + quoted(b.name) + ", \"values\": " + std::to_string(b.values) + ", \"mismatches\": " +
               std::to_string(b.mismatches) + "}";
    });
    // Every call reads the same weights, so part of them can still be in the device cache. In a model other layers run in
    // between. Compare arms with these times; do not read them as the cost of a layer.
    js << "\n  ],\n  \"timing_source\": \"device timestamps only; span = first kernel start to last kernel end; per call\", "
          "\"weights_reused_by_every_call\": true, "
          "\"timing_caveat\": \"Every call reads the same weights, so part of them can remain in device cache; compare arms, do not read as cold layer cost.\", "
          "\"timings\": [\n    " << joined(r.timings, ",\n    ", [&](const Timing& t) {
        return "{\"op\": " + quoted(t.op) + ", \"arm\": " + quoted(t.arm) + ", \"path\": " + quoted(t.path) + ", \"m\": " +
               std::to_string(t.m) + ", \"launches_per_call\": " + std::to_string(t.launches) + ", \"burst_calls\": " +
               std::to_string(o.iters) + ",\n     \"single_span\": " + to_json(t.single_span) + ",\n     \"single_kernel_sum\": " +
               to_json(t.single_kernel) + ",\n     \"burst_span\": " + to_json(t.burst_span) + ",\n     \"burst_kernel_sum\": " +
               to_json(t.burst_kernel) + "}";
    });
    js << "\n  ]\n}\n";
    return js.str();
}

void write_file(const std::string& path, const std::string& text, const std::string& avoid_path) {
    struct stat a {}, b {};
    if (!avoid_path.empty() && ::stat(avoid_path.c_str(), &a) == 0 && ::stat(path.c_str(), &b) == 0 &&
        a.st_dev == b.st_dev && a.st_ino == b.st_ino)
        throw std::runtime_error("refusing to overwrite input GGUF: " + path);
    std::ofstream f(path, std::ios::binary | std::ios::trunc);
    f << text;
    f.close();
    if (!f) throw std::runtime_error("cannot write " + path);
}

// Prints a short summary, writes the JSON and returns the exit code.
int finish(const Options& o, const Fixture& f, const Report& r, bool torn_down, const std::string& header) {
    const bool ok = numbers_ok(f, r) && torn_down;
    const std::string text = to_json(o, f, r, ok, torn_down, header);
    if (o.json.empty()) std::fputs(text.c_str(), stdout);
    else write_file(o.json, text, o.gguf);
    FILE* const out = o.json.empty() ? stderr : stdout;  // keeps stdout valid JSON when it carries the report
    for (const Accuracy& a : r.accuracy)
        std::fprintf(out, "%-42s %s %-18s M=%u max_abs=%.4e rel_l2=%.4e max_rel_err_floor=%.4e nonfinite=%zu\n", a.op.c_str(),
                     a.projection, a.domain, a.m, a.max_abs, a.rel_l2, a.max_rel_err_floor, a.nonfinite);
    size_t wrong = 0;
    for (const BitCheck& b : r.bits) {
        wrong += b.mismatches != 0;
        if (b.mismatches) std::fprintf(out, "FAIL: %s: %zu of %zu values differ\n", b.name.c_str(), b.mismatches, b.values);
    }
    std::fprintf(out, "bit checks: %zu of %zu passed\n", r.bits.size() - wrong, r.bits.size());
    for (const Timing& t : r.timings)
        std::fprintf(out, "%-32s %-10s %-34s M=%u launches=%u single=%.3f us burst=%.3f us per call\n", t.op.c_str(), t.arm.c_str(),
                     t.path.c_str(), t.m, t.launches, t.single_span.median(), t.burst_span.median());
    std::fprintf(out, "%s\n", ok ? "PASS" : "FAIL");
    return !torn_down ? kExitTeardown : ok ? 0 : 1;
}
// ==== end shared block ====

constexpr uint64_t kWaitNs = 30'000'000'000ull;  // a hung card must fail the run, not block it forever

void ze(ze_result_t r, const char* what) {
    if (r == ZE_RESULT_SUCCESS) return;
    char code[32];
    std::snprintf(code, sizeof code, " failed: 0x%x", static_cast<unsigned>(r));
    throw std::runtime_error(what + std::string(code));
}
#define ZE_CALL(fn, ...) ze(fn(__VA_ARGS__), #fn)
// The number, because arcane_tb_status_string is in libarcane_tier_b_v0.so and this runner links only the Q8 planar library.
void facade(arcane_tb_status_t s, const char* what) {
    if (s != ARCANE_TB_OK)
        throw std::runtime_error(std::string(what) + ": arcane_tb_status_t " + std::to_string(s) + " (arcane_tier_b_v0.h)");
}
#define TB_CALL(fn, ...) facade(fn(__VA_ARGS__), #fn)

template <class T>
T described(ze_structure_type_t type) {
    T t{};
    t.stype = type;
    return t;
}

struct Card {
    ze_driver_handle_t driver;
    ze_device_handle_t device;
};
Card find_card(const std::string& bdf) {
    ZE_CALL(zeInit, ZE_INIT_FLAG_GPU_ONLY);
    uint32_t nd = 0;
    ZE_CALL(zeDriverGet, &nd, nullptr);
    std::vector<ze_driver_handle_t> drivers(nd);
    ZE_CALL(zeDriverGet, &nd, drivers.data());
    std::string seen;
    for (ze_driver_handle_t driver : drivers) {
        uint32_t n = 0;
        ZE_CALL(zeDeviceGet, driver, &n, nullptr);
        std::vector<ze_device_handle_t> devices(n);
        ZE_CALL(zeDeviceGet, driver, &n, devices.data());
        for (ze_device_handle_t device : devices) {
            auto pci = described<ze_pci_ext_properties_t>(ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES);
            if (zeDevicePciGetPropertiesExt(device, &pci) != ZE_RESULT_SUCCESS) continue;
            char have[48];
            std::snprintf(have, sizeof have, "%04x:%02x:%02x.%x", pci.address.domain, pci.address.bus, pci.address.device,
                          pci.address.function);
            if (bdf == have) return {driver, device};
            seen += std::string(" ") + have;
        }
    }
    throw std::runtime_error("no Level Zero GPU at " + bdf + "; visible:" + (seen.empty() ? " none" : seen));
}

uint32_t compute_ordinal(ze_device_handle_t device) {
    uint32_t n = 0;
    ZE_CALL(zeDeviceGetCommandQueueGroupProperties, device, &n, nullptr);
    std::vector<ze_command_queue_group_properties_t> groups(
        n, described<ze_command_queue_group_properties_t>(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES));
    ZE_CALL(zeDeviceGetCommandQueueGroupProperties, device, &n, groups.data());
    for (uint32_t i = 0; i < n; ++i)
        if (groups[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE) return i;
    throw std::runtime_error("no compute queue group");
}

// Destroys handles in reverse order of creation. A failed step stops the rest: after a failed drain the GPU may still use
// them, and process exit is the safe way to release them. `clean` outlives this object, so main sees a failure on every
// path, also when an exception unwinds.
class Teardown {
public:
    explicit Teardown(bool& clean) : clean_(clean) {}
    Teardown(const Teardown&) = delete;
    ~Teardown() { run(); }
    void add(const char* what, std::function<bool()> fn) { steps_.push_back({what, std::move(fn)}); }
    bool run() {
        while (!steps_.empty()) {
            const Step step = std::move(steps_.back());
            steps_.pop_back();
            if (!step.fn()) {
                std::fprintf(stderr, "teardown: %s failed\n", step.what);
                steps_.clear();
                clean_ = false;
            }
        }
        return clean_;
    }

private:
    struct Step {
        const char* what;
        std::function<bool()> fn;
    };
    bool& clean_;
    std::vector<Step> steps_;
};

// One compute command list, immediate or regular. Launch order comes only from events.
struct Lane {
    const char* name;
    ze_command_list_handle_t list = nullptr;
    ze_command_queue_handle_t queue = nullptr;  // regular lists only

    void begin() const {
        if (queue) ZE_CALL(zeCommandListReset, list);
    }
    void submit() const {
        if (!queue) return;
        ZE_CALL(zeCommandListClose, list);
        ze_command_list_handle_t l = list;
        ZE_CALL(zeCommandQueueExecuteCommandLists, queue, 1, &l, nullptr);
    }
    ze_result_t drain() const {
        return queue ? zeCommandQueueSynchronize(queue, kWaitNs) : zeCommandListHostSynchronize(list, kWaitNs);
    }
    void wait() const { ze(drain(), "waiting for the command list"); }
};

// Records one launch that waits for `before`, if any, and signals `after`.
using Append = std::function<void(ze_command_list_handle_t, ze_event_handle_t before, ze_event_handle_t after)>;

class EngineB {
public:
    EngineB(const Options& o, const Fixture& f, const std::vector<uint8_t>& zebin, bool& clean)
        : f_(f), iters_(o.iters), reps_(o.reps), teardown_(clean) {
        const Card card = find_card(o.bdf);
        device_ = card.device;
        ZE_CALL(zeDeviceGetProperties, device_, &device_properties_);
        ZE_CALL(zeDriverGetProperties, card.driver, &driver_properties_);
        // With the 1.2 structure the resolution is in cycles per second; the old one gave nanoseconds per cycle.
        if (device_properties_.timerResolution < 1'000'000 || device_properties_.kernelTimestampValidBits == 0)
            throw std::runtime_error("the driver does not report a usable timestamp clock");
        const auto cd = described<ze_context_desc_t>(ZE_STRUCTURE_TYPE_CONTEXT_DESC);
        ZE_CALL(zeContextCreate, card.driver, &cd, &context_);
        teardown_.add("zeContextDestroy", [c = context_] { return zeContextDestroy(c) == ZE_RESULT_SUCCESS; });

        // Buffers. The staging buffer holds the largest of them.
        const size_t x_bytes = size_t{kRows} * f.k * sizeof(float);
        staging_bytes_ = std::max({f.w[0].size(), f.w[1].size(), f.w[2].size(), x_bytes, output_bytes(0), output_bytes(1), output_bytes(2)});
        staging_ = alloc(staging_bytes_, true);
        x_ = static_cast<float*>(alloc(x_bytes, false));
        gamma_ = static_cast<float*>(alloc(f.k * sizeof(float), false));
        for (int t = 0; t < 3; ++t) {
            w_[t] = static_cast<uint8_t*>(alloc(f.w[t].size(), false));
            y_[t] = static_cast<float*>(alloc(output_bytes(t), false));
        }

        // Module and plans.
        TB_CALL(arcane_tb_q8p_module_create, nullptr, context_, device_, zebin.data(), zebin.size(), &module_);
        teardown_.add("arcane_tb_q8p_module_destroy", [m = module_] { return arcane_tb_q8p_module_destroy(m) == ARCANE_TB_OK; });
        for (const uint32_t m : kAllMs) {
            for (int t = 0; t < 3; ++t) plan_gemm(t, f.n[t], m);
            plan_gemm(0, kShortlist, m);
            arcane_tb_rms_norm_q8_planar_qkv_desc_t d{};
            d.struct_size = sizeof d;
            d.n_q = f.n[0], d.n_k = f.n[1], d.n_v = f.n[2], d.k = f.k, d.m = m, d.eps = f.eps;
            arcane_tb_plan_t* p = nullptr;
            TB_CALL(arcane_tb_plan_create_rms_norm_q8_planar_qkv, module_, &d, &p);
            fused_plans_[m] = keep(p);
        }

        // Lists: a synchronous one for copies and the two measured ones.
        const uint32_t ordinal = compute_ordinal(device_);
        auto qd = described<ze_command_queue_desc_t>(ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC);
        qd.ordinal = ordinal;
        qd.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
        ZE_CALL(zeCommandListCreateImmediate, context_, device_, &qd, &copies_);
        own_list(copies_);
        qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        ZE_CALL(zeCommandListCreateImmediate, context_, device_, &qd, &lanes_[0].list);
        own_list(lanes_[0].list);
        ZE_CALL(zeCommandQueueCreate, context_, device_, &qd, &lanes_[1].queue);
        teardown_.add("zeCommandQueueDestroy", [q = lanes_[1].queue] { return zeCommandQueueDestroy(q) == ZE_RESULT_SUCCESS; });
        auto ld = described<ze_command_list_desc_t>(ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC);
        ld.commandQueueGroupOrdinal = ordinal;
        ZE_CALL(zeCommandListCreate, context_, device_, &ld, &lanes_[1].list);
        own_list(lanes_[1].list);

        // One timestamp event per launch of a burst. Only the last has host scope; the others are read after the drain.
        auto pd = described<ze_event_pool_desc_t>(ZE_STRUCTURE_TYPE_EVENT_POOL_DESC);
        pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE | ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP;
        pd.count = static_cast<uint32_t>(iters_);
        ze_event_pool_handle_t pool = nullptr;
        ZE_CALL(zeEventPoolCreate, context_, &pd, 1, &device_, &pool);
        teardown_.add("zeEventPoolDestroy", [pool] { return zeEventPoolDestroy(pool) == ZE_RESULT_SUCCESS; });
        for (uint32_t i = 0; i < pd.count; ++i) {
            auto ed = described<ze_event_desc_t>(ZE_STRUCTURE_TYPE_EVENT_DESC);
            ed.index = i;
            ed.signal = i + 1 == pd.count ? ZE_EVENT_SCOPE_FLAG_HOST : 0;
            ze_event_handle_t e = nullptr;
            ZE_CALL(zeEventCreate, pool, &ed, &e);
            teardown_.add("zeEventDestroy", [e] { return zeEventDestroy(e) == ZE_RESULT_SUCCESS; });
            events_.push_back(e);
        }
        // Runs before everything above is destroyed: the GPU may still be using it.
        for (const Lane& lane : lanes_)
            teardown_.add("drain", [lane] { return lane.drain() == ZE_RESULT_SUCCESS; });

        for (int t = 0; t < 3; ++t) upload(w_[t], f.w[t].data(), f.w[t].size());
        upload(gamma_, f.gamma.data(), f.gamma.size() * sizeof(float));
    }

    void load_x(const Floats& x) { upload(x_, x.data(), x.size() * sizeof(float)); }

    Floats gemm(int t, uint32_t n, uint32_t m, uint32_t row) {
        poison(t);
        once(lanes_[0], append_gemm(t, n, m, row));
        return read(t, size_t{m} * n);
    }
    Qkv fused(uint32_t m, uint32_t row) {
        for (int t = 0; t < 3; ++t) poison(t);
        once(lanes_[0], append_fused(m, row));
        return read_all(m);
    }

    // Both operations at every M on both lists. What the timed launches leave must have the bits of an untimed call.
    void time_all(Report& r) {
        for (const uint32_t m : kMs) {
            const Floats want_gemm = gemm(0, f_.n[0], m, 0);
            const Qkv want_fused = fused(m, 0);
            for (const Lane& lane : lanes_) {
                const std::string after = std::string(" after timing, ") + lane.name + ", M=" + std::to_string(m);
                poison(0);
                r.timings.push_back(measure(lane, "q8_planar_gemm", "gemm_q", m, append_gemm(0, f_.n[0], m, 0)));
                r.bits.push_back(same_bits("q8_planar_gemm Q" + after, read(0, want_gemm.size()), want_gemm));
                for (int t = 0; t < 3; ++t) poison(t);
                r.timings.push_back(measure(lane, "rms_norm_q8_planar_qkv", "fused", m, append_fused(m, 0)));
                const Qkv got = read_all(m);
                for (int t = 0; t < 3; ++t)
                    r.bits.push_back(same_bits(std::string("rms_norm_q8_planar_qkv ") + kProjection[t] + after, got[t], want_fused[t]));
            }
        }
    }

    bool close() { return teardown_.run(); }
    const ze_device_properties_t& device() const { return device_properties_; }
    uint32_t driver_version() const { return driver_properties_.driverVersion; }

private:
    size_t output_bytes(int t) const { return size_t{kRows} * f_.n[t] * sizeof(float); }
    void* alloc(size_t bytes, bool host) {
        const auto dd = described<ze_device_mem_alloc_desc_t>(ZE_STRUCTURE_TYPE_DEVICE_MEM_ALLOC_DESC);
        const auto hd = described<ze_host_mem_alloc_desc_t>(ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC);
        void* p = nullptr;
        if (host) ZE_CALL(zeMemAllocHost, context_, &hd, bytes, ARCANE_TB_BUFFER_ALIGN, &p);
        else ZE_CALL(zeMemAllocDevice, context_, &dd, bytes, ARCANE_TB_BUFFER_ALIGN, device_, &p);
        teardown_.add("zeMemFree", [c = context_, p] { return zeMemFree(c, p) == ZE_RESULT_SUCCESS; });
        return p;
    }
    void own_list(ze_command_list_handle_t l) {
        teardown_.add("zeCommandListDestroy", [l] { return zeCommandListDestroy(l) == ZE_RESULT_SUCCESS; });
    }
    arcane_tb_plan_t* keep(arcane_tb_plan_t* p) {
        teardown_.add("arcane_tb_q8p_plan_destroy", [p] { return arcane_tb_q8p_plan_destroy(p) == ARCANE_TB_OK; });
        size_t scratch = 1;
        TB_CALL(arcane_tb_q8p_plan_workspace_bytes, p, &scratch);
        if (scratch) throw std::runtime_error("a plan asks for scratch memory");
        return p;
    }
    // n rows of a weight that stores f.n[t]: the scales and the reduction order follow the stored height.
    void plan_gemm(int t, uint32_t n, uint32_t m) {
        arcane_tb_q8_planar_gemm_desc_t d{};
        d.struct_size = sizeof d;
        d.contract = ARCANE_TB_Q8P_SHORTLIST;
        d.n = n, d.k = f_.k, d.m = m;
        d.weight_rows = d.geometry_rows = f_.n[t];
        arcane_tb_plan_t* p = nullptr;
        TB_CALL(arcane_tb_plan_create_q8_planar_gemm, module_, &d, &p);
        gemm_plans_[{t, n, m}] = keep(p);
    }

    void copy(void* to, const void* from, size_t bytes) {
        ZE_CALL(zeCommandListAppendMemoryCopy, copies_, to, from, bytes, nullptr, 0, nullptr);
    }
    void upload(void* to, const void* from, size_t bytes) {
        if (bytes > staging_bytes_) throw std::logic_error("the staging buffer is too small");
        std::memcpy(staging_, from, bytes);
        copy(to, staging_, bytes);
    }
    Floats read(int t, size_t n) {
        if (n * sizeof(float) > staging_bytes_) throw std::logic_error("the staging buffer is too small for read");
        copy(staging_, y_[t], n * sizeof(float));
        const float* p = static_cast<const float*>(staging_);
        return Floats(p, p + n);
    }
    Qkv read_all(uint32_t m) { return {read(0, size_t{m} * f_.n[0]), read(1, size_t{m} * f_.n[1]), read(2, size_t{m} * f_.n[2])}; }
    void poison(int t) {
        const uint32_t nan = 0xffffffffu;
        ZE_CALL(zeCommandListAppendMemoryFill, copies_, y_[t], &nan, sizeof nan, output_bytes(t), nullptr, 0, nullptr);
    }

    Append append_gemm(int t, uint32_t n, uint32_t m, uint32_t row) {
        return [this, t, plan = gemm_plans_.at({t, n, m}), x = x_ + size_t{row} * f_.k](
                   ze_command_list_handle_t list, ze_event_handle_t before, ze_event_handle_t after) {
            TB_CALL(arcane_tb_append_q8_planar_gemm, plan, list, w_[t], x, y_[t], nullptr, after, before ? 1 : 0,
                    before ? &before : nullptr);
        };
    }
    Append append_fused(uint32_t m, uint32_t row) {
        return [this, plan = fused_plans_.at(m), x = x_ + size_t{row} * f_.k](
                   ze_command_list_handle_t list, ze_event_handle_t before, ze_event_handle_t after) {
            TB_CALL(arcane_tb_append_rms_norm_q8_planar_qkv, plan, list, x, gamma_, w_[0], w_[1], w_[2], y_[0], y_[1], y_[2],
                    after, before ? 1 : 0, before ? &before : nullptr);
        };
    }

    void once(const Lane& lane, const Append& append) {
        ZE_CALL(zeEventHostReset, events_.back());
        lane.begin();
        append(lane.list, nullptr, events_.back());
        lane.submit();
        ZE_CALL(zeEventHostSynchronize, events_.back(), kWaitNs);
        lane.wait();
    }
    void burst(const Lane& lane, const Append& append) {
        for (ze_event_handle_t e : events_) ZE_CALL(zeEventHostReset, e);
        lane.begin();
        for (size_t i = 0; i < events_.size(); ++i) append(lane.list, i ? events_[i - 1] : nullptr, events_[i]);
        lane.submit();
        ZE_CALL(zeEventHostSynchronize, events_.back(), kWaitNs);
        lane.wait();
    }

    ze_kernel_timestamp_data_t timestamps(ze_event_handle_t e) const {
        ze_kernel_timestamp_result_t r{};
        ZE_CALL(zeEventQueryKernelTimestamp, e, &r);
        return r.global;
    }
    double microseconds(uint64_t from, uint64_t to) const {  // the counter may wrap once in between
        const uint32_t bits = device_properties_.kernelTimestampValidBits;
        const uint64_t ticks = (to - from) & (bits >= 64 ? ~0ull : (1ull << bits) - 1);
        if (ticks == 0) throw std::runtime_error("a kernel has no duration: the timestamps are not usable");
        return static_cast<double>(ticks) * 1e6 / static_cast<double>(device_properties_.timerResolution);
    }

    Timing measure(const Lane& lane, const char* op, const char* path, uint32_t m, const Append& append) {
        Timing t{op, std::string("tier_b_") + lane.name, path, m, 1, {}, {}, {}, {}};
        burst(lane, append);  // warm up clocks
        for (int i = 0; i < kSingleSamples; ++i) {
            once(lane, append);
            const auto k = timestamps(events_.back());
            t.single_span.samples.push_back(microseconds(k.kernelStart, k.kernelEnd));
        }
        t.single_kernel = t.single_span;  // one kernel per call
        for (int i = 0; i < reps_; ++i) {
            burst(lane, append);
            double kernels = 0;
            for (ze_event_handle_t e : events_) {
                const auto k = timestamps(e);
                kernels += microseconds(k.kernelStart, k.kernelEnd);
            }
            t.burst_span.samples.push_back(
                microseconds(timestamps(events_.front()).kernelStart, timestamps(events_.back()).kernelEnd) / iters_);
            t.burst_kernel.samples.push_back(kernels / iters_);
        }
        return t;
    }

    const Fixture& f_;
    const int iters_, reps_;
    Teardown teardown_;
    ze_device_handle_t device_ = nullptr;
    ze_context_handle_t context_ = nullptr;
    ze_device_properties_t device_properties_ = described<ze_device_properties_t>(ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2);
    ze_driver_properties_t driver_properties_ = described<ze_driver_properties_t>(ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES);
    void* staging_ = nullptr;
    size_t staging_bytes_ = 0;
    float *x_ = nullptr, *gamma_ = nullptr, *y_[3] = {};
    uint8_t* w_[3] = {};
    arcane_tb_module_t* module_ = nullptr;
    std::map<std::tuple<int, uint32_t, uint32_t>, arcane_tb_plan_t*> gemm_plans_;  // tensor, n, m
    std::map<uint32_t, arcane_tb_plan_t*> fused_plans_;
    ze_command_list_handle_t copies_ = nullptr;
    Lane lanes_[2] = {{"imm"}, {"reg"}};
    std::vector<ze_event_handle_t> events_;
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (flag == "--check-only") {
            o.check_only = true;
            continue;
        }
        if (i + 1 >= argc) throw std::invalid_argument("missing value or unknown option: " + flag);
        const std::string value = argv[++i];
        if (flag == "--gguf") o.gguf = value;
        else if (flag == "--zebin") o.zebin = value;
        else if (flag == "--out-json") o.json = value;
        else if (flag == "--bdf") o.bdf = value;
        else if (flag == "--iters") o.iters = positive(flag, value);
        else if (flag == "--reps") o.reps = positive(flag, value);
        else throw std::invalid_argument("unknown option: " + flag);
    }
    if (o.gguf.empty() || o.zebin.empty()) throw std::invalid_argument("--gguf and --zebin are required");
    if (o.bdf.empty() && !o.check_only) throw std::invalid_argument("--bdf is required: never run on an unnamed card");
    return o;
}

// The host model of the kernels (their roundings and reduction order) against the FP64 reference, first and last 16 columns.
// Shows that the fixture, the planar copy and the reference agree without a card.
bool model_agrees(const Fixture& f) {
    bool ok = true;
    for (const Domain& d : f.domains)
        for (int t = 0; t < 3; ++t) {
            const uint32_t wg_k = tb::shortlist_config(f.n[t], f.k).wg_k;
            double err2 = 0, ref2 = 0;
            for (uint32_t m = 0; m < kRows; ++m)
                for (uint32_t i = 0; i < 32; ++i) {
                    const uint32_t n = i < 16 ? i : f.n[t] - 32 + i;
                    const double got = tb::host::project_model(f.w[t].data(), f.n[t], f.k, n, m, wg_k, [&](uint32_t r, uint32_t c) {
                        return tb::host::clamp_to_fp16(d.x[size_t{r} * f.k + c]);
                    });
                    const double ref = d.gemm_ref[t][size_t{m} * f.n[t] + n];
                    err2 += (got - ref) * (got - ref);
                    ref2 += ref * ref;
                }
            const double rel = std::sqrt(err2 / ref2);
            std::printf("%s %s: host model against FP64, 32 columns: rel_l2 %.3e, values beyond 65504: %zu\n", d.name,
                        kProjection[t], rel, d.saturated);
            ok &= rel < kGrossRelL2 && d.saturated == 0;
        }
    return ok;
}

int run(const Options& o, bool& clean) {
    std::ifstream file(o.zebin, std::ios::binary);
    const std::vector<uint8_t> zebin((std::istreambuf_iterator<char>(file)), std::istreambuf_iterator<char>());
    if (!file || zebin.empty()) throw std::runtime_error("cannot read " + o.zebin);
    uint32_t kernels = 0;
    TB_CALL(arcane_tb_q8p_zebin_check, zebin.data(), zebin.size(), &kernels);
    if (kernels != (ARCANE_TB_KERNEL_Q8_PLANAR_GEMM | ARCANE_TB_KERNEL_RMS_NORM_Q8_PLANAR_QKV))
        throw std::runtime_error("the .zebin does not hold both operations");
    const Fixture f = load_fixture(o.gguf);
    if (o.check_only) return model_agrees(f) ? 0 : 1;

    Report r;
    EngineB engine(o, f, zebin, clean);
    qualify(engine, f, r);
    engine.load_x(f.domains[0].x);
    engine.time_all(r);
    const bool torn_down = engine.close();

    const ze_device_properties_t& d = engine.device();
    std::ostringstream header;
    header << "  \"tier\": \"B\", \"device\": " << quoted(d.name) << ", \"driver_version\": " << engine.driver_version()
           << ",\n  \"zebin\": " << quoted(o.zebin) << ", \"zebin_fnv1a64\": " << hex(fnv1a64(zebin.data(), zebin.size()))
           << ",\n  \"ordering\": \"event_chain\", \"accuracy_list\": \"imm\", \"timer_hz\": " << d.timerResolution
           << ", \"timestamp_valid_bits\": " << d.kernelTimestampValidBits << ",\n";
    return finish(o, f, r, torn_down, header.str());
}

}  // namespace

int main(int argc, char** argv) {
    bool clean = true;
    try {
        return run(parse(argc, argv), clean);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tier_b_q8p_qual_runner: %s\n", e.what());
        return clean ? 2 : kExitTeardown;
    }
}
