// SPDX-License-Identifier: MIT-0
// IKC I3 q8_0-planar@1 row dot (Xe2 ESIMD) on Intel Arc Pro B70: correctness and fail-closed gate.
//
// Self-contained single TU. The kernel is vendored from the IKC six-backend minimal examples (sycl_esimd_dot.cpp)
// with two changes: `xv` is not const, because simd::bit_cast_view() is a non-const member in icpx 2026.3, and the
// kernel is a functor that carries its properties in get(properties_tag).
//
// Layout: N > 0, K > 0, K % 64 == 0
//   plane 0  packed[0 .. N*K)                  int8
//   plane 1  packed[N*K .. N*K + 2*N*(K/32))   little-endian binary16, one scale per 32 elements
//
// Build (precise math is required: fast math may drop the leading +0.0f and return -0.0):
//   icpx -std=c++20 -O2 -fsycl -fp-model=precise -ffp-contract=off -Wall -Wextra \
//     arcane/tests/ikc_xvendor/test_ikc_sycl_esimd_dot_b70.cpp -o /tmp/test_ikc_sycl_esimd_dot_b70
//
// Not covered: FP32-subnormal products and sums. ESIMD kernels flush those by default, and the vendored kernel does not
// ask for anything else. FP16-subnormal scales are covered; they are decoded with integer operations.
//
// Exit codes: 0 = all pass, 1 = a test failed, 2 = no B70 or a runtime error.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <bit>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef __FAST_MATH__
#error "Build with -fp-model=precise: this test checks signed zeros and non-finite values."
#endif

namespace ikc_i3 {

namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;
namespace esimd = sycl::ext::intel::esimd;

constexpr uint32_t kTagQ8Planar = 0x51385031u;       // "Q8P1"
constexpr uint32_t kTagQ8Interleaved = 0x51384930u;  // "Q8I0", rejected
constexpr uint32_t kTagMxfp4 = 0x4D584634u;          // "MXF4", rejected
constexpr uint32_t kTagNvfp4 = 0x4E564634u;          // "NVF4", rejected

constexpr uint32_t kScaleFp16 = 1u;
constexpr uint32_t kScaleFp32 = 2u;         // rejected
constexpr uint32_t kScaleBf16 = 3u;         // rejected
constexpr uint32_t kScaleFp8E4m3fn = 4u;    // rejected
constexpr uint32_t kScaleFp8E4m3fnuz = 5u;  // rejected

constexpr std::size_t kBlockElems = 32;
constexpr std::size_t kScaleBytes = 2;
constexpr uint32_t kKAlign = 64;

constexpr int32_t kOk = 0;
constexpr int32_t kErrNullPtr = -1;
constexpr int32_t kErrTagMismatch = -2;
constexpr int32_t kErrBadShape = -3;
constexpr int32_t kErrNonfinite = -4;
constexpr int32_t kErrOverflow = -5;

constexpr int kIkcXe2GrfSize = 128;
constexpr std::size_t kIkcXe2WgSize = 16;
static_assert(!(kIkcXe2GrfSize == 256 && kIkcXe2WgSize > 512), "Xe2 zeKernelCreate 0x78000013 guard");

// ---------------------------------------------------------------------------------------------------------------------
// Device: FP32 and integer only
// ---------------------------------------------------------------------------------------------------------------------

ESIMD_INLINE float fp16_to_f32(uint16_t h) SYCL_ESIMD_FUNCTION {
    const uint32_t sign = (static_cast<uint32_t>(h >> 15) & 1u) << 31;
    const uint32_t exp = static_cast<uint32_t>(h >> 10) & 0x1Fu;
    uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t bits = 0u;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            int32_t e = -14;
            while ((mant & 0x0400u) == 0u) {
                mant <<= 1;
                --e;
            }
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | ((mant & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = mant == 0u ? (sign | 0x7F800000u) : (sign | 0x7FC00000u | (mant << 13));
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return sycl::bit_cast<float>(bits);
}

ESIMD_INLINE bool f32_finite(float v) SYCL_ESIMD_FUNCTION {
    return (sycl::bit_cast<uint32_t>(v) & 0x7F800000u) != 0x7F800000u;
}

ESIMD_INLINE float reduce32_tree(esimd::simd<float, 32> v) SYCL_ESIMD_FUNCTION {
    esimd::simd<float, 16> s16 = v.select<16, 1>(0) + v.select<16, 1>(16);
    esimd::simd<float, 8> s8 = s16.select<8, 1>(0) + s16.select<8, 1>(8);
    esimd::simd<float, 4> s4 = s8.select<4, 1>(0) + s8.select<4, 1>(4);
    esimd::simd<float, 2> s2 = s4.select<2, 1>(0) + s4.select<2, 1>(2);
    return s2[0] + s2[1];
}

// One work-item per row. Errors that concern the whole call go to global_status[0], non-finite rows to row_status[row].
struct Q8PlanarDotKernel {
    const uint8_t* packed;
    const float* x;
    float* y;
    int32_t N;
    int32_t K;
    uint32_t layout_tag;
    uint32_t scale_tag;
    int32_t* global_status;
    int32_t* row_status;

    auto get(syclex::properties_tag) const {
        return syclex::properties{syclex::sub_group_size<1>, intelex::grf_size<kIkcXe2GrfSize>};
    }

    void operator()(sycl::nd_item<1> item) const SYCL_ESIMD_KERNEL {
        const std::size_t gid = item.get_global_id(0);
        if (!global_status || !row_status) return;
        if (!packed || !x || !y) {
            if (gid == 0u) global_status[0] = kErrNullPtr;
            return;
        }
        if (layout_tag != kTagQ8Planar || scale_tag != kScaleFp16) {
            if (gid == 0u) global_status[0] = kErrTagMismatch;
            return;
        }
        if (N <= 0 || K <= 0 || (static_cast<uint32_t>(K) % kKAlign) != 0u) {
            if (gid == 0u) global_status[0] = kErrBadShape;
            return;
        }
        const std::size_t n = static_cast<std::size_t>(N);
        const std::size_t k = static_cast<std::size_t>(K);
        const std::size_t bpr = k / kBlockElems;
        constexpr std::size_t kMax = static_cast<std::size_t>(-1);
        if (n > kMax / k || n > kMax / bpr) {
            if (gid == 0u) global_status[0] = kErrOverflow;
            return;
        }
        const std::size_t qs_bytes = n * k;
        const std::size_t nblk = n * bpr;
        if (nblk > kMax / kScaleBytes || nblk * kScaleBytes > kMax - qs_bytes) {
            if (gid == 0u) global_status[0] = kErrOverflow;
            return;
        }
        if (gid == 0u) global_status[0] = kOk;
        if (gid >= n) return;

        float acc = 0.0f;
        int row_bad = 0;
        for (std::size_t blk = 0u; blk < bpr; ++blk) {
            const std::size_t b = gid * bpr + blk;
            const std::size_t s_off = qs_bytes + b * kScaleBytes;
            const uint16_t d_bits = static_cast<uint16_t>(static_cast<uint32_t>(packed[s_off]) |
                                                          (static_cast<uint32_t>(packed[s_off + 1u]) << 8));
            if ((d_bits & 0x7C00u) == 0x7C00u) {
                row_bad = 1;
                continue;
            }
            const float d = fp16_to_f32(d_bits);
            const esimd::simd<int8_t, 32> q8 =
                esimd::block_load<int8_t, 32>(reinterpret_cast<const int8_t*>(packed + b * kBlockElems));
            esimd::simd<float, 32> xv = esimd::block_load<float, 32>(x + blk * kBlockElems);  // not const, see the top
            const esimd::simd<uint32_t, 32> xb = xv.bit_cast_view<uint32_t>();
            if (((xb & 0x7F800000u) == 0x7F800000u).any()) {
                row_bad = 1;
                continue;
            }
            const esimd::simd<float, 32> prod = esimd::convert<float>(q8) * xv;
            acc += d * reduce32_tree(prod);
        }
        if (row_bad || !f32_finite(acc)) {
            row_status[gid] = kErrNonfinite;
            return;  // fail closed: y[gid] stays untouched
        }
        y[gid] = acc;
        row_status[gid] = kOk;
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Host: launch
// ---------------------------------------------------------------------------------------------------------------------

constexpr uint32_t kYSentinel = 0x7FC01234u;
constexpr int32_t kStatusSentinel = 99;

template <typename T>
class DeviceBuf {
public:
    DeviceBuf(sycl::queue& q, const std::vector<T>& src)
        : q_(q), n_(src.size()), p_(sycl::aligned_alloc_device<T>(64, src.size(), q)) {
        if (p_ == nullptr) throw std::runtime_error("sycl::aligned_alloc_device returned nullptr");
        q_.memcpy(p_, src.data(), n_ * sizeof(T)).wait_and_throw();
    }
    ~DeviceBuf() {
        try {
            q_.wait();
            sycl::free(p_, q_);
        } catch (...) {
        }
    }
    DeviceBuf(const DeviceBuf&) = delete;
    DeviceBuf& operator=(const DeviceBuf&) = delete;

    T* get() const { return p_; }
    std::vector<T> read() const {
        std::vector<T> dst(n_);
        q_.memcpy(dst.data(), p_, n_ * sizeof(T)).wait_and_throw();
        return dst;
    }

private:
    sycl::queue& q_;
    std::size_t n_;
    T* p_;
};

struct Fixture {
    int32_t N = 0, K = 0;
    std::vector<int8_t> qs;        // N*K
    std::vector<uint16_t> scales;  // N*(K/32)
    std::vector<float> x;          // K

    Fixture(int32_t n, int32_t k)
        : N(n), K(k), qs(size_t(n) * k), scales(size_t(n) * k / kBlockElems, 0x3C00u), x(size_t(k)) {}

    int8_t& q(int32_t row, int32_t c) { return qs[size_t(row) * K + c]; }
    uint16_t& scale(int32_t row, int32_t blk) { return scales[size_t(row) * (K / kBlockElems) + blk]; }

    std::vector<uint8_t> pack() const {
        std::vector<uint8_t> p;
        p.reserve(qs.size() + scales.size() * kScaleBytes);
        for (const int8_t v : qs) p.push_back(static_cast<uint8_t>(v));
        for (const uint16_t s : scales) {
            p.push_back(static_cast<uint8_t>(s & 0xFFu));
            p.push_back(static_cast<uint8_t>(s >> 8));
        }
        return p;
    }
};

// What the kernel is told, when that differs from the fixture.
struct Call {
    int32_t N, K;
    uint32_t layout_tag = kTagQ8Planar;
    uint32_t scale_tag = kScaleFp16;
    bool null_packed = false, null_x = false, null_y = false;
};

struct Output {
    std::vector<uint32_t> y;  // bits, with rows past N as a guard
    std::vector<int32_t> row_status;
    int32_t global_status;
};

Output launch(sycl::queue& queue, const Fixture& f, const Call& call) {
    const std::size_t rows = static_cast<std::size_t>(f.N);
    const std::size_t global = (rows + kIkcXe2WgSize - 1) / kIkcXe2WgSize * kIkcXe2WgSize;
    const DeviceBuf<uint8_t> packed(queue, f.pack());
    const DeviceBuf<float> x(queue, f.x);
    const DeviceBuf<uint32_t> y(queue, std::vector<uint32_t>(global + kIkcXe2WgSize, kYSentinel));
    const DeviceBuf<int32_t> row_status(queue, std::vector<int32_t>(global + kIkcXe2WgSize, kStatusSentinel));
    const DeviceBuf<int32_t> global_status(queue, std::vector<int32_t>(1, kStatusSentinel));

    const Q8PlanarDotKernel kernel{call.null_packed ? nullptr : packed.get(),
                                   call.null_x ? nullptr : x.get(),
                                   call.null_y ? nullptr : reinterpret_cast<float*>(y.get()),
                                   call.N,
                                   call.K,
                                   call.layout_tag,
                                   call.scale_tag,
                                   global_status.get(),
                                   row_status.get()};
    queue.parallel_for(sycl::nd_range<1>(sycl::range<1>(global), sycl::range<1>(kIkcXe2WgSize)), kernel)
        .wait_and_throw();
    return {y.read(), row_status.read(), global_status.read()[0]};
}

// ---------------------------------------------------------------------------------------------------------------------
// Host: FP64 oracle and grading
// ---------------------------------------------------------------------------------------------------------------------

// Independent of the kernel's bit-level decoder. Finite inputs only.
double fp16_to_f64(uint16_t h) {
    const int exp = (h >> 10) & 0x1F;
    const int mant = h & 0x3FF;
    const double mag = exp == 0 ? std::ldexp(mant, -24) : std::ldexp(1024 + mant, exp - 25);
    return (h & 0x8000u) ? -mag : mag;
}

struct Golden {
    double value = 0.0;
    double abs_sum = 0.0;  // sum of |d * q * x|
};

Golden oracle_row(const Fixture& f, int32_t row) {
    Golden g;
    for (int32_t c = 0; c < f.K; ++c) {
        const double d = fp16_to_f64(f.scales[size_t(row) * (f.K / kBlockElems) + c / kBlockElems]);
        const double term = d * (static_cast<double>(f.qs[size_t(row) * f.K + c]) * static_cast<double>(f.x[c]));
        g.value += term;
        g.abs_sum += std::abs(term);
    }
    return g;
}

double gamma_n(double n, double u) { return n * u / (1.0 - n * u); }

// Higham: |computed - exact| <= gamma_m * sum|d*q*x|, where m is the most roundings any term passes through:
// 1 (q*x) + 5 (32-element tree) + 1 (times d) + K/32 (block sums). The second term covers the oracle's own rounding.
double higham_bound(const Fixture& f, const Golden& g) {
    const double m = 7.0 + static_cast<double>(f.K / kBlockElems);
    return (gamma_n(m, 0x1p-24) + gamma_n(f.K + 2.0, 0x1p-53)) * g.abs_sum;
}

class Suite {
public:
    explicit Suite(sycl::queue& q) : queue_(q) {}

    // Rows in bad_rows must fail closed. Rows in exact_rows have no rounding in any step, so their bits must match.
    void rows(const std::string& name, const Fixture& f, uint64_t exact_rows = 0, uint64_t bad_rows = 0) {
        const Output out = launch(queue_, f, Call{f.N, f.K});
        bool ok = out.global_status == kOk;
        double max_ratio = 0.0;
        int exact = 0, loose = 0;
        for (int32_t r = 0; r < f.N; ++r) {
            const uint32_t bits = out.y[r];
            if ((bad_rows >> r) & 1u) {
                if (bits != kYSentinel || out.row_status[r] != kErrNonfinite) {
                    ok = false;
                    std::printf("  row %d: expected fail-closed, got y=0x%08X status=%d\n", r, bits, out.row_status[r]);
                }
                continue;
            }
            const Golden g = oracle_row(f, r);
            const double bound = higham_bound(f, g);
            const bool finite = (bits & 0x7F800000u) != 0x7F800000u;
            const double err = finite ? std::abs(static_cast<double>(std::bit_cast<float>(bits)) - g.value) : 0.0;
            const uint32_t golden_bits = std::bit_cast<uint32_t>(static_cast<float>(g.value));
            const bool need_exact = (exact_rows >> r) & 1u;
            const bool row_ok =
                finite && out.row_status[r] == kOk && err <= bound && (!need_exact || bits == golden_bits);
            if (!row_ok) {
                ok = false;
                std::printf("  row %d: y=0x%08X golden=0x%08X (%.17g) err=%.3e bound=%.3e status=%d%s\n", r, bits,
                            golden_bits, g.value, err, bound, out.row_status[r], need_exact ? " [bit-exact row]" : "");
            }
            if (bound > 0.0) max_ratio = std::max(max_ratio, err / bound);
            exact += bits == golden_bits;
            loose += !need_exact && bound >= std::abs(g.value);
        }
        ok &= untouched(out, f.N);
        std::printf("%s %-34s N=%d K=%d gs=%d max_err/bound=%.3e bits_equal=%d/%d bound_over_value=%d\n",
                    ok ? "PASS" : "FAIL", name.c_str(), f.N, f.K, out.global_status, max_ratio, exact, f.N, loose);
        count(ok);
    }

    // The whole call must be rejected with this code, and nothing else may be written.
    void rejected(const std::string& name, const Fixture& f, const Call& call, int32_t code) {
        const Output out = launch(queue_, f, call);
        const bool ok = out.global_status == code && untouched(out, 0);
        std::printf("%s %-34s gs=%d expected=%d\n", ok ? "PASS" : "FAIL", name.c_str(), out.global_status, code);
        count(ok);
    }

    int passed() const { return passed_; }
    int total() const { return total_; }

private:
    static bool untouched(const Output& out, int32_t first_row) {
        for (std::size_t r = static_cast<std::size_t>(first_row); r < out.y.size(); ++r) {
            if (out.y[r] != kYSentinel || out.row_status[r] != kStatusSentinel) {
                std::printf("  row %zu: written, y=0x%08X status=%d\n", r, out.y[r], out.row_status[r]);
                return false;
            }
        }
        return true;
    }
    void count(bool ok) {
        ++total_;
        passed_ += ok;
    }

    sycl::queue& queue_;
    int passed_ = 0, total_ = 0;
};

// ---------------------------------------------------------------------------------------------------------------------
// Host: fixtures
// ---------------------------------------------------------------------------------------------------------------------

// Rows 0-2 use power-of-two scales and x in multiples of 1/8, so every step is exact. Row 3 rounds.
Fixture mixed_fixture() {
    Fixture f(4, 64);
    for (int32_t c = 0; c < f.K; ++c) f.x[c] = c % 16 == 5 ? -0.0f : static_cast<float>((c * 17) % 29 - 14) * 0.125f;
    f.x[0] = 2.0f;
    f.x[1] = -1.75f;
    for (int32_t r = 0; r < f.N; ++r) {
        for (int32_t c = 0; c < f.K; ++c) {
            f.q(r, c) = static_cast<int8_t>(((r * 2 + c / 32) * 37 + (c % 32) * 13) % 255 - 128);
        }
        f.q(r, 0) = -128;
        f.q(r, 1) = 127;
        f.q(r, 5) = -128;  // times -0.0
    }
    const uint16_t scales[8] = {0x3C00, 0xB800, 0x3800, 0x3400, 0xC000, 0x3C00, 0x3555, 0x2E66};
    f.scales.assign(scales, scales + 8);
    return f;
}

// Every product is a signed zero. The accumulator starts at +0.0, so each row must be exactly +0.0 (0x00000000).
// Row 0 has only -0.0 products: it returns 0x80000000 if the compiler drops the initial +0.0.
Fixture signed_zero_fixture() {
    Fixture f(4, 64);
    for (float& v : f.x) v = -0.0f;
    const int8_t q[4] = {127, -128, 1, -1};
    const uint16_t scales[4] = {0x3C00, 0x3C00, 0xBC00, 0x8000};
    for (int32_t r = 0; r < f.N; ++r) {
        for (int32_t c = 0; c < f.K; ++c) f.q(r, c) = q[r];
        f.scale(r, 0) = f.scale(r, 1) = scales[r];
    }
    return f;
}

// One scale per row, so a wrong decode cannot hide. Small integers keep every step exact.
Fixture scale_range_fixture() {
    const uint16_t scales[6] = {0x0001, 0x03FF, 0x0400, 0x8001, 0x8200, 0x7BFF};
    Fixture f(6, 64);
    for (int32_t c = 0; c < f.K; ++c) f.x[c] = static_cast<float>(c % 3 - 1);
    for (int32_t r = 0; r < f.N; ++r) {
        for (int32_t c = 0; c < f.K; ++c) f.q(r, c) = static_cast<int8_t>((r * 11 + c * 5) % 63 - 31);
        f.scale(r, 0) = f.scale(r, 1) = scales[r];
    }
    return f;
}

// 2^20 terms cancel inside a block (elements 0 and 1 meet only in the last tree step) and between blocks.
Fixture cancellation_fixture() {
    Fixture f(4, 128);
    for (int32_t c = 0; c < f.K; ++c) {
        const int32_t i = c % 32;
        f.x[c] = i < 2 ? 0x1p20f : i == 2 ? 1.0f : 0.1f * static_cast<float>((c * 29) % 37 - 18);
    }
    // Row 0: 2^20 - 2^20 + 1, + 2^20, - 2^20. Every partial sum is an integer below 2^24, so the result is exactly 1.
    f.q(0, 0) = 1;
    f.q(0, 1) = -1;
    f.q(0, 2) = 1;
    f.q(0, 32) = 1;
    f.q(0, 64) = -1;
    const int8_t big[4][2] = {{0, 0}, {100, -100}, {127, 127}, {-128, 127}};
    const uint16_t scales[4][4] = {{0x3C00, 0x3C00, 0x3C00, 0x3C00},
                                   {0x3C00, 0x3800, 0xBC00, 0x3555},
                                   {0x3C00, 0xBC00, 0x3555, 0xB555},
                                   {0x7BFF, 0xFBFF, 0x3C00, 0xBC00}};
    for (int32_t r = 0; r < f.N; ++r) {
        for (int32_t b = 0; b < 4; ++b) f.scale(r, b) = scales[r][b];
        if (r == 0) continue;
        for (int32_t c = 0; c < f.K; ++c) {
            const int32_t i = c % 32;
            f.q(r, c) = i < 2 ? big[r][i] : static_cast<int8_t>((i * 13) % 41 - 20);
        }
    }
    return f;
}

Fixture random_fixture() {
    uint64_t state = 0x1DC0B70E223ull;
    const auto next = [&state]() -> uint32_t {  // splitmix64
        uint64_t z = (state += 0x9E3779B97F4A7C15ull);
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
        z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
        return static_cast<uint32_t>((z ^ (z >> 31)) >> 32);
    };
    Fixture f(64, 1024);
    for (int8_t& q : f.qs) q = static_cast<int8_t>(static_cast<int32_t>(next() >> 24) - 128);
    for (std::size_t b = 0; b < f.scales.size(); ++b) {
        const uint32_t r = next();
        const uint32_t exp = b % 17 == 0 ? 0u : 8u + (r >> 16) % 12u;  // some subnormal scales, the rest 2^-7 .. 2^5
        f.scales[b] = static_cast<uint16_t>((r & 0x83FFu) | (exp << 10));
    }
    for (float& v : f.x) v = static_cast<float>(static_cast<int32_t>(next() >> 8) - (1 << 23)) * 0x1p-21f;
    return f;
}

// Finite inputs whose sum overflows FP32, in row 2 only.
Fixture overflow_fixture() {
    Fixture f(4, 64);
    for (float& v : f.x) v = 3.0e37f;
    for (int32_t r = 0; r < f.N; ++r) f.q(r, r) = 1;
    for (int32_t c = 0; c < f.K; ++c) f.q(2, c) = 127;
    return f;
}

// ---------------------------------------------------------------------------------------------------------------------
// Host: device gate and main
// ---------------------------------------------------------------------------------------------------------------------

uint32_t pci_device_id(const sycl::device& dev) {
    if (!dev.has(sycl::aspect::ext_intel_device_id)) return 0;
    return static_cast<uint32_t>(dev.get_info<sycl::ext::intel::info::device::device_id>());
}

// First B70 that ONEAPI_DEVICE_SELECTOR leaves visible. No other GPU may produce the PASS line.
sycl::device find_b70() {
    for (const sycl::device& dev : sycl::device::get_devices(sycl::info::device_type::gpu)) {
        const std::string name = dev.get_info<sycl::info::device::name>();
        if (dev.get_info<sycl::info::device::vendor_id>() != 0x8086u) continue;
        if (pci_device_id(dev) != 0xE223u && name.find("B70") == std::string::npos) continue;
        if (!dev.has(sycl::aspect::ext_intel_esimd)) continue;
        std::printf("device: %s (8086:%04X) driver %s\n", name.c_str(), pci_device_id(dev),
                    dev.get_info<sycl::info::device::driver_version>().c_str());
        return dev;
    }
    throw std::runtime_error("no Intel Arc Pro B70 (8086:E223) with ESIMD support is visible");
}

int run() {
    const auto on_async_error = [](sycl::exception_list errors) {
        for (const std::exception_ptr& e : errors) std::rethrow_exception(e);
    };
    sycl::queue queue(find_b70(), on_async_error, sycl::property_list{sycl::property::queue::in_order()});
    Suite suite(queue);

    const Fixture mixed = mixed_fixture();
    suite.rows("pos/int8_extremes_mixed_signs", mixed, 0b0111);
    suite.rows("pos/signed_zero", signed_zero_fixture(), 0b1111);
    suite.rows("pos/fp16_scale_range", scale_range_fixture(), 0b111111);
    suite.rows("pos/cancellation", cancellation_fixture(), 0b0001);
    suite.rows("pos/random_64x1024", random_fixture());

    const Call good{mixed.N, mixed.K};
    const auto rejected = [&](const char* name, int32_t code, auto&& change) {
        Call call = good;
        change(call);
        suite.rejected(name, mixed, call, code);
    };
    rejected("neg/layout_Q8I0", kErrTagMismatch, [](Call& c) { c.layout_tag = kTagQ8Interleaved; });
    rejected("neg/layout_MXF4", kErrTagMismatch, [](Call& c) { c.layout_tag = kTagMxfp4; });
    rejected("neg/layout_NVF4", kErrTagMismatch, [](Call& c) { c.layout_tag = kTagNvfp4; });
    rejected("neg/scale_FP32", kErrTagMismatch, [](Call& c) { c.scale_tag = kScaleFp32; });
    rejected("neg/scale_BF16", kErrTagMismatch, [](Call& c) { c.scale_tag = kScaleBf16; });
    rejected("neg/scale_FP8_E4M3FN", kErrTagMismatch, [](Call& c) { c.scale_tag = kScaleFp8E4m3fn; });
    rejected("neg/scale_FP8_E4M3FNUZ", kErrTagMismatch, [](Call& c) { c.scale_tag = kScaleFp8E4m3fnuz; });
    rejected("neg/shape_N0", kErrBadShape, [](Call& c) { c.N = 0; });
    rejected("neg/shape_K0", kErrBadShape, [](Call& c) { c.K = 0; });
    rejected("neg/shape_K32", kErrBadShape, [](Call& c) { c.K = 32; });
    rejected("neg/null_packed", kErrNullPtr, [](Call& c) { c.null_packed = true; });
    rejected("neg/null_x", kErrNullPtr, [](Call& c) { c.null_x = true; });
    rejected("neg/null_y", kErrNullPtr, [](Call& c) { c.null_y = true; });

    // A bad scale belongs to one row: that row fails closed and the other three still return correct values.
    const struct { const char* name; uint16_t bits; } bad_scales[] = {
        {"neg/scale_+Inf_row1", 0x7C00}, {"neg/scale_NaN_row1", 0x7E00}, {"neg/scale_-Inf_row1", 0xFC00}};
    for (const auto& s : bad_scales) {
        Fixture f = mixed;
        f.scale(1, 1) = s.bits;
        suite.rows(s.name, f, 0b0101, 0b0010);
    }

    // x is shared by all rows, so one bad element must fail every row, whatever the weights are.
    const struct { const char* name; uint32_t bits; } bad_x[] = {
        {"neg/x_NaN_all_rows", 0x7FC00000}, {"neg/x_+Inf_all_rows", 0x7F800000}, {"neg/x_-Inf_all_rows", 0xFF800000}};
    for (const auto& b : bad_x) {
        Fixture f = mixed;
        f.x[39] = std::bit_cast<float>(b.bits);
        suite.rows(b.name, f, 0, 0b1111);
    }

    suite.rows("neg/finite_inputs_overflow_row2", overflow_fixture(), 0, 0b0100);

    const bool all = suite.passed() == suite.total();
    std::printf("IKC_I3_SYCL_ESIMD_B70_%s %d/%d\n", all ? "PASS" : "FAIL", suite.passed(), suite.total());
    return all ? 0 : 1;
}

}  // namespace ikc_i3

int main() {
    std::fesetenv(FE_DFL_ENV);  // the oracle must not inherit a flush-to-zero mode from the runtime's startup code
    try {
        return ikc_i3::run();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "IKC_I3_SYCL_ESIMD_B70_ERROR %s\n", e.what());
    }
    return 2;
}
