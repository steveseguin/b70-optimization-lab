// SPDX-License-Identifier: MIT-0 OR Apache-2.0
// Tier A runner for the Q8 planar operations on real weights: accuracy against FP64, bit equality, device time, and the
// fused RMSNorm + Q/K/V kernel against the fastest unfused path.
//
//   tier_a_q8p_qual_runner --gguf <path> --bdf <bdf> [--out-json <path>] [--iters N] [--reps R]
//
//   icpx -fsycl -std=c++20 -O2 -fp-model=precise -Iarcane/include -Iarcane/include/loaders -Iarcane/include/runtime
//        -o tier_a_q8p_qual_runner arcane/tests/tier_b/tier_a_q8p_qual_runner.cpp                      (one line)
//   Compile the device code with the same floating-point options as the .zebin, or the bits may differ between the tiers.
//
// Weights: blk.3.attn_{q,k,v} (Q8_0) and blk.3.attn_norm (F32) of the GGUF, which is only read. Every offset comes from
// its header.
// Timing: SYCL event profiling timestamps, never a host clock, on one in-order queue. The operations are
//   q8_planar_gemm           Q matrix, the kernel of launch_q8p_dpas_m8
//   rms_norm                 both candidates for the baseline: the 32-lane RmsNormRow of Tier B v0 and the 256-lane kernel
//                            of launch_rmsnorm. The faster one at each M goes into the baseline.
//   unfused_rms_norm_qkv     M = 1, 4: norm + 3 GEMMs (4 launches). M = 5, 8: norm + grouped QKV (2 launches).
//   rms_norm_q8_planar_qkv   the fused kernel, 1 launch
// Fused and unfused results are not expected to be bit-equal (they add the squares in another order); both are compared
// with FP64 instead. No profiling hook is passed to a launcher, so B70_PROF has no effect here.
//
// Exit code: 0 all checks passed, 1 a check failed, 2 bad usage or a runtime error, 4 the queue could not be drained or
// memory not freed. After 4 the card may still be busy: start nothing else on it.
#include "../../include/kernels/dpas/xe2_q8p_dpas_m8.hpp"
#include "../../include/kernels/dpas/xe2_q8p_qkv_grouped_m8.hpp"
#include "../../include/kernels/norm_hc/xe2_depth_mix.hpp"
#include "../../include/kernels/registry/q8_0_planar_v0.hpp"
#include "../../include/kernels/tier_b/tier_b_v0_kernels.hpp"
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
#include <utility>
#include <vector>

namespace tb = tier_b_q8p;
namespace grouped = b70::q8p_qkv_grouped;
namespace mix = b70::depth_mix;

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

constexpr int kWgK = 16;  // threads per work-group that the 9B shapes select; the constructor checks it

sycl::device find_device(const std::string& bdf) {
    std::string seen;
    for (const auto& d : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        if (d.get_backend() != sycl::backend::ext_oneapi_level_zero || !d.has(sycl::aspect::ext_intel_pci_address)) continue;
        const std::string have = d.get_info<sycl::ext::intel::info::device::pci_address>();
        if (have == bdf) return d;
        seen += " " + have;
    }
    throw std::runtime_error("no Level Zero GPU at " + bdf + "; visible:" + (seen.empty() ? " none" : seen));
}

// Device memory of one queue. Drains the queue before it frees anything, also when an exception unwinds. After a failed
// drain the GPU may still use the memory, so it is left to process exit. `clean` outlives this object, so main sees it.
class Memory {
public:
    Memory(sycl::queue q, bool& clean) : q_(std::move(q)), clean_(clean) {}
    Memory(const Memory&) = delete;
    ~Memory() { release(); }
    template <class T>
    T* alloc(size_t n) {
        T* p = sycl::aligned_alloc_device<T>(64, n, q_);
        if (!p) throw std::runtime_error("USM allocation failed");
        blocks_.push_back(p);
        return p;
    }
    bool release() noexcept {
        try {
            if (clean_ && !blocks_.empty()) {
                q_.wait_and_throw();
                for (; !blocks_.empty(); blocks_.pop_back()) sycl::free(blocks_.back(), q_);
            }
        } catch (const std::exception& e) {
            std::fprintf(stderr, "teardown: drain or free failed: %s\n", e.what());
            clean_ = false;
        } catch (...) {
            std::fprintf(stderr, "teardown: drain or free failed\n");
            clean_ = false;
        }
        return clean_;
    }

private:
    sycl::queue q_;
    bool& clean_;
    std::vector<void*> blocks_;
};

using Events = std::vector<sycl::event>;

sycl::queue make_queue(const std::string& bdf) {
    const auto rethrow = [](sycl::exception_list list) {
        for (const auto& e : list) std::rethrow_exception(e);
    };
    return sycl::queue(find_device(bdf), rethrow,
                       {sycl::property::queue::in_order{}, sycl::property::queue::enable_profiling{}});
}

class EngineA {
public:
    EngineA(const Options& o, const Fixture& f, bool& clean)
        : f_(f), iters_(o.iters), reps_(o.reps), q_(make_queue(o.bdf)), memory_(q_, clean) {
        const auto plan = grouped::plan_grouped_q8p_qkv(n(0), n(1), n(2), k());
        if (!plan.valid || plan.wg_k != kWgK || f.k != mix::WG * mix::MV_MAX)
            throw std::runtime_error("this runner times only K = 4096 weights with 16 threads per work-group");
        const size_t x_values = size_t{kRows} * f.k;
        x_ = memory_.alloc<float>(x_values);
        normalized_ = memory_.alloc<float>(x_values);
        gamma_ = memory_.alloc<float>(f.k);
        for (int t = 0; t < 3; ++t) {
            w_[t] = memory_.alloc<uint8_t>(f.w[t].size());
            y_[t] = memory_.alloc<float>(size_t{kRows} * f.n[t]);
            q_.memcpy(w_[t], f.w[t].data(), f.w[t].size());
        }
        q_.memcpy(gamma_, f.gamma.data(), f.k * sizeof(float));
        q_.wait_and_throw();
    }

    void load_x(const Floats& x) {
        q_.memcpy(x_, x.data(), x.size() * sizeof(float));
        q_.wait_and_throw();
    }
    Floats gemm(int t, uint32_t rows, uint32_t m, uint32_t row) {
        poison();
        launch_gemm(t, static_cast<int>(rows), m, x_ + size_t{row} * f_.k, nullptr);
        return read(t, size_t{m} * rows);
    }
    Qkv fused(uint32_t m, uint32_t row) {
        poison();
        launch_fused(m, x_ + size_t{row} * f_.k, nullptr);
        return read_all(m);
    }

    // Accuracy of the unfused path, so that both sides of the comparison have an error, and the grouped kernel against the
    // three GEMMs it stands for, bit for bit.
    void qualify_unfused(Report& r) {
        for (const Domain& d : f_.domains) {
            load_x(d.x);
            for (const uint32_t m : kMs)
                for (const int lanes : {32, 256}) {
                    const Qkv y = unfused(lanes, m, m > 4);
                    const std::string op = "unfused_norm" + std::to_string(lanes) + (m > 4 ? "_grouped_qkv" : "_3_gemm");
                    for (int t = 0; t < 3; ++t) r.accuracy.push_back(accuracy(op, t, d, m, y[t], d.fused_ref[t]));
                    if (m <= 4) continue;
                    const Qkv split = unfused(lanes, m, false);
                    for (int t = 0; t < 3; ++t)
                        r.bits.push_back(same_bits("grouped QKV vs 3 GEMMs " + std::string(kProjection[t]) + " " + d.name + ", norm " +
                                                       std::to_string(lanes) + ", M=" + std::to_string(m), y[t], split[t]));
                }
        }
    }

    void time_all(Report& r) {
        for (const uint32_t m : kMs) {
            const std::string after = " after timing, M=" + std::to_string(m);
            const Floats want_gemm = gemm(0, f_.n[0], m, 0);
            poison();
            r.timings.push_back(measure("q8_planar_gemm", "gemm_q", m, 1, [&](Events& e) { launch_gemm(0, n(0), m, x_, &e); }));
            r.bits.push_back(same_bits("q8_planar_gemm Q" + after, read(0, want_gemm.size()), want_gemm));

            // Which norm is faster decides the baseline at this M; both measurements are in the report.
            int lanes = 0;
            double best = 0;
            for (const int candidate : {32, 256}) {
                r.timings.push_back(measure("rms_norm", "norm" + std::to_string(candidate), m, 1,
                                            [&](Events& e) { launch_norm(candidate, m, &e); }));
                const double us = r.timings.back().burst_span.median();
                if (lanes == 0 || us < best) lanes = candidate, best = us;
            }

            const bool group = m > 4 && grouped_accepts(m);
            const Qkv want_unfused = unfused(lanes, m, group);
            poison();
            r.timings.push_back(measure("unfused_rms_norm_qkv", "norm" + std::to_string(lanes) + (group ? "+grouped_qkv" : "+3_gemm"),
                                        m, group ? 2 : 4, [&](Events& e) { launch_unfused(lanes, m, group, &e); }));
            check_outputs(r, "unfused_rms_norm_qkv ", after, m, want_unfused);

            const Qkv want_fused = fused(m, 0);
            poison();
            r.timings.push_back(measure("rms_norm_q8_planar_qkv", "fused", m, 1, [&](Events& e) { launch_fused(m, x_, &e); }));
            check_outputs(r, "rms_norm_q8_planar_qkv ", after, m, want_fused);
        }
    }

    bool close() { return memory_.release(); }
    sycl::device device() const { return q_.get_device(); }

private:
    int n(int t) const { return static_cast<int>(f_.n[t]); }
    int k() const { return static_cast<int>(f_.k); }
    const uint32_t* scales(int t) const { return reinterpret_cast<const uint32_t*>(w_[t] + tb::scale_offset(f_.n[t], f_.k)); }

    // All outputs, and the buffer between norm and projection, become NaN.
    void poison() {
        for (int t = 0; t < 3; ++t) q_.memset(y_[t], 0xff, size_t{kRows} * f_.n[t] * sizeof(float));
        q_.memset(normalized_, 0xff, size_t{kRows} * f_.k * sizeof(float));
        q_.wait_and_throw();
    }
    Floats read(int t, size_t values) {
        Floats v(values);
        q_.memcpy(v.data(), y_[t], values * sizeof(float));
        q_.wait_and_throw();
        return v;
    }
    Qkv read_all(uint32_t m) { return {read(0, size_t{m} * f_.n[0]), read(1, size_t{m} * f_.n[1]), read(2, size_t{m} * f_.n[2])}; }
    void check_outputs(Report& r, const std::string& op, const std::string& after, uint32_t m, const Qkv& want) {
        const Qkv got = read_all(m);
        for (int t = 0; t < 3; ++t) r.bits.push_back(same_bits(op + kProjection[t] + after, got[t], want[t]));
    }

    // Launchers. Without `events` they go through the public functions. Those do not return their event, so a timed call
    // submits the same kernel through the function underneath; its output is then compared with that of the public one.
    static void accepted(bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string(what) + " refused the shape");
    }
    void launch_gemm(int t, int rows, uint32_t m, const float* x, Events* events) {
        const int M = static_cast<int>(m);
        if (!events)
            return accepted(b70::q8p_dpas::launch_q8p_dpas_m8(q_, b70::GGML_Q8_0_P, w_[t], x, y_[t], rows, k(), M, nullptr, false, n(t)),
                            "launch_q8p_dpas_m8");
        events->push_back(m <= 4 ? b70::q8p_dpas::launch_q8p_dpas_slice<4, 1, kWgK, false>(q_, w_[t], scales(t), x, y_[t], rows, k(), M, nullptr, false)
                                 : b70::q8p_dpas::launch_q8p_dpas_slice<8, 1, kWgK, false>(q_, w_[t], scales(t), x, y_[t], rows, k(), M, nullptr, false));
    }
    bool grouped_accepts(uint32_t m) const {
        return grouped::can_launch_q8p_qkv_grouped_m8(q_, b70::GGML_Q8_0_P, w_[0], y_[0], n(0), b70::GGML_Q8_0_P, w_[1], y_[1], n(1),
                                                      b70::GGML_Q8_0_P, w_[2], y_[2], n(2), normalized_, k(), static_cast<int>(m));
    }
    void launch_grouped(uint32_t m, Events* events) {
        const int M = static_cast<int>(m);
        if (!events)
            return accepted(grouped::launch_q8p_qkv_grouped_m8(q_, b70::GGML_Q8_0_P, w_[0], y_[0], n(0), b70::GGML_Q8_0_P, w_[1], y_[1],
                                                               n(1), b70::GGML_Q8_0_P, w_[2], y_[2], n(2), normalized_, k(), M),
                            "launch_q8p_qkv_grouped_m8");
        const auto p = grouped::plan_grouped_q8p_qkv(n(0), n(1), n(2), k());
        events->push_back(grouped::launch_q8p_qkv_grouped_wgk<8, kWgK>(q_, w_[0], scales(0), y_[0], n(0), w_[1], scales(1), y_[1], n(1),
                                                                       w_[2], scales(2), y_[2], n(2), normalized_, k(), M, p.g_q,
                                                                       p.g_qk, p.g_total));
    }
    void launch_norm(int lanes, uint32_t m, Events* events) {
        if (lanes == 32) {
            const sycl::nd_range<1> range(size_t{m} * tier_b_v0::kRmsLanes, tier_b_v0::kRmsLanes);
            const sycl::event e = q_.parallel_for(range, tier_b_v0::RmsNormRow{x_, gamma_, normalized_, f_.eps, f_.k});
            if (events) events->push_back(e);
            return;
        }
        mix::NormArgs a;
        a.j[0].x = x_, a.j[0].x_ld = f_.k, a.j[0].w = gamma_, a.j[0].y = normalized_, a.j[0].y_ld = f_.k;
        a.nj = 1, a.nrows = static_cast<int>(m), a.n = k(), a.eps = f_.eps;
        if (!events) return mix::launch_rmsnorm(q_, a);
        events->push_back(q_.submit([&](sycl::handler& h) {
            const mix::detail::NormK<mix::MV_MAX, true> kernel{a, sycl::local_accessor<float, 1>(mix::NSG, h)};
            h.parallel_for(sycl::nd_range<1>(size_t{m} * mix::WG, mix::WG), kernel);
        }));
    }
    void launch_unfused(int lanes, uint32_t m, bool group, Events* events) {
        launch_norm(lanes, m, events);
        if (group) return launch_grouped(m, events);
        for (int t = 0; t < 3; ++t) launch_gemm(t, n(t), m, normalized_, events);
    }
    Qkv unfused(int lanes, uint32_t m, bool group) {
        poison();
        launch_unfused(lanes, m, group, nullptr);
        return read_all(m);
    }
    void launch_fused(uint32_t m, const float* x, Events* events) {
        accepted(tb::qkv_shape_ok(f_.n[0], f_.n[1], f_.n[2], f_.k, m), "rms_norm_q8_planar_qkv");
        const tb::QkvArgs args{x, gamma_, {w_[0], w_[1], w_[2]}, {y_[0], y_[1], y_[2]}, {f_.n[0], f_.n[1], f_.n[2]}, f_.k, m, f_.eps};
        const size_t groups = size_t{tb::tile_groups(f_.n[0], 1)} + tb::tile_groups(f_.n[1], 1) + tb::tile_groups(f_.n[2], 1);
        const sycl::nd_range<2> range({groups, kWgK}, {1, kWgK});
        const sycl::event e = m <= 4 ? q_.parallel_for(range, tb::RmsNormQ8PlanarQkv<4, kWgK>{args})
                                     : q_.parallel_for(range, tb::RmsNormQ8PlanarQkv<8, kWgK>{args});
        if (events) events->push_back(e);
    }

    // Span and kernel time in microseconds of the launches in `events`, which have completed.
    static std::pair<double, double> durations(const Events& events) {
        uint64_t first = UINT64_MAX, last = 0, kernels = 0;
        for (const sycl::event& e : events) {
            const uint64_t start = e.get_profiling_info<sycl::info::event_profiling::command_start>();
            const uint64_t end = e.get_profiling_info<sycl::info::event_profiling::command_end>();
            if (end <= start) throw std::runtime_error("a kernel has no duration: the timestamps are not usable");
            first = std::min(first, start);
            last = std::max(last, end);
            kernels += end - start;
        }
        return {static_cast<double>(last - first) * 1e-3, static_cast<double>(kernels) * 1e-3};
    }

    // The queue is in order, so a burst is a serial chain like the event chain of the Tier B runner.
    Timing measure(const char* op, const std::string& path, uint32_t m, uint32_t launches, const std::function<void(Events&)>& launch) {
        Timing t{op, "tier_a", path, m, launches, {}, {}, {}, {}};
        Events events;
        const auto run = [&](int calls) {
            events.clear();
            for (int i = 0; i < calls; ++i) launch(events);
            q_.wait_and_throw();
            if (events.size() != size_t{launches} * static_cast<size_t>(calls))
                throw std::logic_error("unexpected number of launches in " + t.op);
            return durations(events);
        };
        run(iters_);  // warm up clocks
        for (int i = 0; i < kSingleSamples; ++i) {
            const auto [span, kernels] = run(1);
            t.single_span.samples.push_back(span);
            t.single_kernel.samples.push_back(kernels);
        }
        for (int i = 0; i < reps_; ++i) {
            const auto [span, kernels] = run(iters_);
            t.burst_span.samples.push_back(span / iters_);
            t.burst_kernel.samples.push_back(kernels / iters_);
        }
        return t;
    }

    const Fixture& f_;
    const int iters_, reps_;
    sycl::queue q_;
    Memory memory_;
    float *x_ = nullptr, *normalized_ = nullptr, *gamma_ = nullptr, *y_[3] = {};
    uint8_t* w_[3] = {};
};

Options parse(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        if (i + 1 >= argc) throw std::invalid_argument("missing value or unknown option: " + flag);
        const std::string value = argv[++i];
        if (flag == "--gguf") o.gguf = value;
        else if (flag == "--out-json") o.json = value;
        else if (flag == "--bdf") o.bdf = value;
        else if (flag == "--iters") o.iters = positive(flag, value);
        else if (flag == "--reps") o.reps = positive(flag, value);
        else throw std::invalid_argument("unknown option: " + flag);
    }
    if (o.gguf.empty()) throw std::invalid_argument("--gguf is required");
    if (o.bdf.empty()) throw std::invalid_argument("--bdf is required: never run on an unnamed card");
    return o;
}

int run(const Options& o, bool& clean) {
    const Fixture f = load_fixture(o.gguf);
    Report r;
    EngineA engine(o, f, clean);
    qualify(engine, f, r);
    engine.qualify_unfused(r);
    engine.load_x(f.domains[0].x);
    engine.time_all(r);
    const sycl::device d = engine.device();
    const bool torn_down = engine.close();

    std::ostringstream header;
    header << "  \"tier\": \"A\", \"device\": " << quoted(d.get_info<sycl::info::device::name>())
           << ", \"driver\": " << quoted(d.get_info<sycl::info::device::driver_version>())
           << ",\n  \"ordering\": \"in_order_queue\", \"compiler\": " << quoted(__VERSION__)
           << ",\n  \"profiling_note\": \"SYCL enable_profiling on NEO 40734.11 adds ~16-19 us/launch host timestamp overhead, which inflates multi-launch span when GPU completes faster than host submits. Compare burst_kernel_speedup alongside burst_speedup.\""
           << ",\n  \"fused_vs_unfused\": [\n    ";
    // Both sides Tier A. The verdict is per M, never across M.
    header << joined(kMs, ",\n    ", [&](uint32_t m) {
        const auto find = [&](const char* op) -> const Timing& {
            for (const Timing& t : r.timings)
                if (t.m == m && t.op == op) return t;
            throw std::logic_error("a timing is missing");
        };
        const Timing &split = find("unfused_rms_norm_qkv"), &one = find("rms_norm_q8_planar_qkv");
        return "{\"m\": " + std::to_string(m) + ", \"baseline\": " + quoted(split.path) + ", \"baseline_launches\": " +
               std::to_string(split.launches) + ", \"fused_launches\": " + std::to_string(one.launches) +
               ", \"single_speedup\": " + exact(split.single_span.median() / one.single_span.median()) +
               ", \"single_kernel_speedup\": " + exact(split.single_kernel.median() / one.single_kernel.median()) +
               ", \"burst_speedup\": " + exact(split.burst_span.median() / one.burst_span.median()) +
               ", \"burst_kernel_speedup\": " + exact(split.burst_kernel.median() / one.burst_kernel.median()) + "}";
    }) << "\n  ],\n";
    return finish(o, f, r, torn_down, header.str());
}

}  // namespace

int main(int argc, char** argv) {
    bool clean = true;
    try {
        return run(parse(argc, argv), clean);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "tier_a_q8p_qual_runner: %s\n", e.what());
        return clean ? 2 : kExitTeardown;
    }
}
