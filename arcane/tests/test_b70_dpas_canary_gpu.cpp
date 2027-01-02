// SPDX-License-Identifier: MIT-0
// Intel Arc Pro B70 (8086:E223) XMX dpas.8x8 numerics canary, probing the behavior described in arXiv:2612.37941.
//
// Standalone: SYCL/ESIMD and standard headers only. Each case is one real xmx::dpas<8, 8, float> in an ESIMD kernel.
// Operands come from memory as raw dwords and the result is stored as raw dwords, so no conversion can touch the bits.
// Every case is replicated over the 8 rows and 16 lanes; lane 0 is printed after checking that all 128 agree.
//
//   1  dual-chain cancellation (arXiv:2612.37941 Alg 1: BF16/FP16 chain = (k/2)%2, TF32 chain = k%2; X holds c)
//   2  BF16 subnormal inputs, accumulator and outputs
//   3  FP16 subnormal inputs (kept) and FP32 accumulator (flushed)
//   4  TF32 subnormal inputs, accumulator and outputs
//   5  TF32 truncation of the low 13 bits, and what it does to NaN
//
// Columns of a result line:
//   ftz    bits with explicit denorm_ftz kernel attribute (+ co-located scalar FP32 denorm probe)
//   allow  bits with explicit denorm_allow kernel attribute; if it differs from ftz, CR0.0 mode is the cause
//   exact  FP64 value of c + sum(a*b) from the unmodified operands, rounded to FP32
//   spec   expected bits according to xmx_ftz_tf32_numerics_spec.md, or "-" where it makes no specific claim
//
// The canary records silicon behavior, so a spec DIFF does not fail the run. It fails if a control case with an exact
// integer result is wrong, if the 128 results of a case disagree, or if one was never written.
//
// Build:
//   icpx -std=c++20 -O2 -fsycl -fp-model=precise -ffp-contract=off -Wall -Wextra \
//     arcane/tests/test_b70_dpas_canary_gpu.cpp -o /tmp/test_b70_dpas_canary_gpu
//
// Exit codes: 0 = clean run, 1 = an integrity check failed, 2 = no B70 or a runtime error.

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/fp_control_kernel_properties.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <bit>
#include <cfenv>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace b70_dpas_canary {

namespace es = sycl::ext::intel::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
namespace syclex = sycl::ext::oneapi::experimental;
namespace intelex = sycl::ext::intel::experimental;

constexpr int kGrfSize = 128;
constexpr std::size_t kWgSize = 16;
static_assert(!(kGrfSize == 256 && kWgSize > 512), "Xe2 zeKernelCreate 0x78000013 guard");

constexpr std::size_t kADwords = 64;     // 8 rows x 8 dwords
constexpr std::size_t kBDwords = 128;    // 8 dwords of depth x 16 lanes, VNNI
constexpr std::size_t kAccDwords = 128;  // 8 rows x 16 lanes

// ---------------------------------------------------------------------------------------------------------------------
// Device
// ---------------------------------------------------------------------------------------------------------------------

struct Operands {
    const int32_t* a;
    const int32_t* b;
    const int32_t* c;
    int32_t* out;
    const int32_t* scalar_in;
    int32_t* scalar_out;
    uint32_t cases;
};

ESIMD_INLINE es::simd<int32_t, 128> load128(const int32_t* p) SYCL_ESIMD_FUNCTION {
    es::simd<int32_t, 128> v;
    v.select<64, 1>(0) = es::block_load<int32_t, 64>(p);
    v.select<64, 1>(64) = es::block_load<int32_t, 64>(p + 64);
    return v;
}

// One case per work-item. The precision is a template argument of dpas, so the operands can stay untyped dwords.
template <xmx::dpas_argument_type P>
ESIMD_INLINE void run_dpas(const Operands& op, std::size_t i) SYCL_ESIMD_FUNCTION {
    if (i >= op.cases) return;
    // Co-located scalar FP32 denorm control: proves CR0.0 denorm mode actually took effect for ALU.
    es::simd<int32_t, 16> s_in_bits = es::block_load<int32_t, 16>(op.scalar_in);
    const es::simd<float, 16> s_in = s_in_bits.bit_cast_view<float>().read();
    es::simd<float, 16> s_res = s_in + s_in;
    es::simd<int32_t, 16> s_out_bits = s_res.bit_cast_view<int32_t>().read();
    es::block_store<int32_t, 16>(op.scalar_out + i * 16, s_out_bits);

    const es::simd<int32_t, 64> a = es::block_load<int32_t, 64>(op.a + i * kADwords);
    const es::simd<int32_t, 128> b = load128(op.b + i * kBDwords);
    es::simd<int32_t, 128> c_bits = load128(op.c + i * kAccDwords);
    const es::simd<float, 128> c = c_bits.bit_cast_view<float>().read();
    es::simd<float, 128> r = xmx::dpas<8, 8, float, float, int32_t, int32_t, P, P>(c, b, a);
    es::simd<int32_t, 128> r_bits = r.bit_cast_view<int32_t>().read();  // not const: select() is a non-const member
    const es::simd<int32_t, 64> lo = r_bits.select<64, 1>(0).read();
    const es::simd<int32_t, 64> hi = r_bits.select<64, 1>(64).read();
    es::block_store<int32_t, 64>(op.out + i * kAccDwords, lo);
    es::block_store<int32_t, 64>(op.out + i * kAccDwords + 64, hi);
}

// NOTE: Intel oneAPI icpx 2026.3 ignores [[add_ir_attributes_function("sycl-floating-point-control", ...)]]
// on ESIMD functor operator() (emitting identical denorm-allow cr0.0=0x400004C0). Using lambda + fp_control<>
// properties in submit_mode() genuinely toggles cr0.0 between FTZ and denorm-allow.

// ---------------------------------------------------------------------------------------------------------------------
// Host: cases
// ---------------------------------------------------------------------------------------------------------------------

enum class Fmt { BF16, FP16, TF32 };
constexpr Fmt kFormats[] = {Fmt::BF16, Fmt::FP16, Fmt::TF32};

const char* fmt_name(Fmt f) { return f == Fmt::BF16 ? "BF16" : f == Fmt::FP16 ? "FP16" : "TF32"; }

uint32_t f32_bits(float v) { return std::bit_cast<uint32_t>(v); }

// Encodes a value that the format represents exactly as zero or a normal number.
uint32_t enc(Fmt f, float v) {
    const uint32_t u = f32_bits(v);
    if (f == Fmt::TF32) return u;
    if (f == Fmt::BF16) return u >> 16;
    const uint32_t sign = (u >> 16) & 0x8000u;
    const uint32_t exp = (u >> 23) & 0xFFu;
    return exp == 0u ? sign : sign | ((exp - 112u) << 10) | ((u >> 13) & 0x3FFu);
}

double decode(Fmt f, uint32_t bits) {
    if (f == Fmt::TF32) return static_cast<double>(std::bit_cast<float>(bits));
    if (f == Fmt::BF16) return static_cast<double>(std::bit_cast<float>(bits << 16));
    const int exp = static_cast<int>((bits >> 10) & 0x1Fu);
    const int mant = static_cast<int>(bits & 0x3FFu);
    const double mag = exp == 0 ? std::ldexp(mant, -24) : std::ldexp(1024 + mant, exp - 25);  // finite inputs only
    return (bits & 0x8000u) ? -mag : mag;
}

struct Term {
    int k;  // position along the accumulation dimension: 0..15 for BF16/FP16, 0..7 for TF32
    uint32_t a, b;
};

struct Case {
    int probe;  // 0 = control
    Fmt fmt;
    std::string label;
    uint32_t c;
    std::vector<Term> terms;       // all other products are 0 * 0
    std::optional<uint32_t> spec;  // any NaN stands for every NaN
    uint32_t got = 0, got_allow = 0;
};

constexpr uint32_t kAnyNan = 0x7FC00000u;

bool is_nan(uint32_t u) { return (u & 0x7FFFFFFFu) > 0x7F800000u; }
bool same(uint32_t x, uint32_t y) { return x == y || (is_nan(x) && is_nan(y)); }

const char* classify(uint32_t u) {
    if (is_nan(u)) return "NaN";
    if (u == 0x7F800000u) return "+Inf";
    if (u == 0xFF800000u) return "-Inf";
    return "finite";
}

uint32_t exact_bits(const Case& c) {
    double sum = static_cast<double>(std::bit_cast<float>(c.c));
    for (const Term& t : c.terms) sum += decode(c.fmt, t.a) * decode(c.fmt, t.b);
    return f32_bits(static_cast<float>(sum));
}

// Integer sums with different weights on even and odd k. They are exact in any order, so a wrong result means that the
// operand layout or the dpas call is broken and no probe can be trusted.
void add_controls(std::vector<Case>& cases) {
    for (const Fmt f : kFormats) {
        Case c{0, f, "control: 0.5 + sum (k+1)*(k odd ? 2 : 1)", f32_bits(0.5f), {}, {}};
        for (int k = 0; k < (f == Fmt::TF32 ? 8 : 16); ++k) {
            c.terms.push_back({k, enc(f, static_cast<float>(k + 1)), enc(f, k % 2 ? 2.0f : 1.0f)});
        }
        c.spec = exact_bits(c);
        cases.push_back(c);
    }
}

void add_probe1(std::vector<Case>& cases) {
    // arXiv:2612.37941 Algorithm 1 chain assignment:
    //   BF16/FP16 (k=16): chain = (k/2) % 2 -> X = {0,1,4,5,8,9,12,13}, Y = {2,3,6,7,10,11,14,15}
    //   TF32      (k=8):  chain = k % 2     -> X = {0,2,4,6},             Y = {1,3,5,7}
    struct Placement { const char* chains; int k_pos, k_neg, k_e; };
    const Placement pair_placements[] = {
        {"XXX", 0, 1, 4}, {"XXX e first", 1, 4, 0}, {"XXY", 0, 1, 2},
        {"XYX", 0, 2, 1}, {"XYY", 0, 2, 3}, {"YYY", 2, 3, 6},
        {"YYX", 2, 3, 0}, {"XX-", 0, 1, -1}, {"YY-", 2, 3, -1}};
    const Placement tf32_placements[] = {
        {"XXX", 0, 2, 4}, {"XXX e first", 2, 4, 0}, {"XXY", 0, 2, 1},
        {"XYX", 0, 1, 2}, {"XYY", 0, 1, 3}, {"YYY", 1, 3, 5},
        {"YYX", 1, 3, 0}, {"XX-", 0, 2, -1}, {"YY-", 1, 3, -1}};

    // FP16 reaches e = 2^-30 only as a product of subnormals. The second FP16 variant scales everything by 4, which
    // keeps the ratio and uses normal operands only.
    struct Variant { Fmt fmt; const char* name; uint32_t one_a, one_b, e_a, e_b; float one_f; float e; };
    const auto plain = [](Fmt f) {
        return Variant{f, "one=1 e=2^-30", enc(f, 1.0f), enc(f, 1.0f), enc(f, 0x1p-30f), enc(f, 1.0f), 1.0f, 0x1p-30f};
    };
    const Variant variants[] = {
        plain(Fmt::BF16),
        {Fmt::FP16, "one=1 e=2^-30 (subnormal operands)", 0x3C00, 0x3C00, 0x0200, 0x0200, 1.0f, 0x1p-30f},
        {Fmt::FP16, "one=4 e=2^-28 (normal operands)", 0x4000, 0x4000, 0x0400, 0x0400, 4.0f, 0x1p-28f},
        plain(Fmt::TF32)};

    for (const Variant& v : variants) {
        const uint32_t sign = v.fmt == Fmt::TF32 ? 0x80000000u : 0x8000u;
        const Placement* plist = (v.fmt == Fmt::TF32) ? tf32_placements : pair_placements;
        for (std::size_t pi = 0; pi < 9; ++pi) {
            const auto& p = plist[pi];
            for (const bool e_negative : {false, true}) {
                if (p.k_e < 0 && e_negative) continue;
                for (const float c : {0.0f, v.e}) {
                    if (p.k_e < 0 && c == 0.0f) continue;
                    std::string label = std::string(v.name) + " chains=" + p.chains;
                    std::vector<Term> terms{{p.k_pos, v.one_a, v.one_b}, {p.k_neg, v.one_a | sign, v.one_b}};
                    if (p.k_e >= 0) {
                        terms.push_back({p.k_e, e_negative ? v.e_a | sign : v.e_a, v.e_b});
                        label += e_negative ? " -e" : " +e";
                    }
                    label += c == 0.0f ? " c=0" : " c=+e";
                    cases.push_back({1, v.fmt, label, f32_bits(c), terms, {}});
                }
            }
        }
        // Canonical arXiv:2612.37941 Alg 1 cancellation test:
        //   c = +one, products {-one, ±e} placed together in chain X vs chain Y.
        const int x0 = 0, x1 = (v.fmt == Fmt::TF32) ? 2 : 1;
        const int y0 = (v.fmt == Fmt::TF32) ? 1 : 2, y1 = 3;
        for (const auto& cp : {std::pair{"canon c=1 XX", std::pair{x0, x1}},
                               std::pair{"canon c=1 YY", std::pair{y0, y1}}}) {
            for (const bool e_neg : {true, false}) {
                std::string label = std::string(v.name) + " " + cp.first + (e_neg ? " (-1,-e)" : " (-1,+e)");
                std::vector<Term> terms{
                    {cp.second.first, v.one_a | sign, v.one_b},
                    {cp.second.second, e_neg ? (v.e_a | sign) : v.e_a, v.e_b}};
                cases.push_back({1, v.fmt, label, f32_bits(v.one_f), terms, {}});
            }
        }
    }
}

// Accumulator cases shared by probes 2-4. 0x003FFFFF is a mid-range FP32 subnormal; 0x007FFFFF is the largest.
void add_accumulator_cases(std::vector<Case>& cases, int probe, Fmt f) {
    cases.push_back({probe, f, "c=subnormal 0x003FFFFF, 0*0", 0x003FFFFFu, {}, 0u});
    cases.push_back({probe, f, "c=max subnormal 0x007FFFFF, 0*0", 0x007FFFFFu, {}, 0u});
    cases.push_back({probe, f, "c=min normal 0x00800000, 0*0", 0x00800000u, {}, 0x00800000u});
}

// BF16 and TF32 have the FP32 exponent range, so input, accumulator and output flushing can each be isolated.
void add_wide_range_ftz(std::vector<Case>& cases, int probe, Fmt f, const std::vector<uint32_t>& subnormals) {
    const uint32_t one = enc(f, 1.0f);
    const uint32_t big = enc(f, 0x1p20f);
    char label[96];
    for (const uint32_t s : subnormals) {
        std::snprintf(label, sizeof(label), "subnormal a=0x%0*X * 1", f == Fmt::TF32 ? 8 : 4, s);
        cases.push_back({probe, f, label, 0u, {{0, s, one}}, 0u});
        std::snprintf(label, sizeof(label), "subnormal a=0x%0*X * 2^20 (normal result: input only)",
                      f == Fmt::TF32 ? 8 : 4, s);
        cases.push_back({probe, f, label, 0u, {{0, s, big}}, 0u});
        std::snprintf(label, sizeof(label), "2^20 * subnormal b=0x%0*X (normal result: input only)",
                      f == Fmt::TF32 ? 8 : 4, s);
        cases.push_back({probe, f, label, 0u, {{0, big, s}}, 0u});
    }
    add_accumulator_cases(cases, probe, f);
    cases.push_back({probe, f, "c=0x007FFFFF + 2^-126 (normal result: c only)", 0x007FFFFFu,
                     {{0, enc(f, 0x1p-126f), one}}, 0x00800000u});
    cases.push_back({probe, f, "2^-64 * 2^-66 = 2^-130 (normal inputs: output only)", 0u,
                     {{0, enc(f, 0x1p-64f), enc(f, 0x1p-66f)}}, 0u});
    cases.push_back({probe, f, "1.5*2^-126 - 2^-126 = 2^-127 (normal inputs: output only)", 0u,
                     {{0, enc(f, 0x1.8p-126f), one}, {2, enc(f, -0x1p-126f), one}}, 0u});
}

// An FP16 product is at least 2^-48, so a subnormal result can only come from c; input and output cannot interact.
void add_probe3(std::vector<Case>& cases) {
    constexpr uint32_t kOne = 0x3C00;
    const auto add = [&](const char* label, uint32_t a, uint32_t b, uint32_t spec) {
        cases.push_back({3, Fmt::FP16, label, 0u, {{0, a, b}}, spec});
    };
    add("a=0x0200 (2^-15) * 1", 0x0200, kOne, 0x38000000u);
    add("a=0x8200 (-2^-15) * 1", 0x8200, kOne, 0xB8000000u);
    add("a=0x0001 (2^-24) * 1", 0x0001, kOne, 0x33800000u);
    add("a=0x03FF (max subnormal) * 1", 0x03FF, kOne, f32_bits(0x1.ff8p-15f));
    add("1 * b=0x0200 (2^-15)", kOne, 0x0200, 0x38000000u);
    add("1 * b=0x0001 (2^-24)", kOne, 0x0001, 0x33800000u);
    add("a=0x0001 * b=0x0001 (2^-48)", 0x0001, 0x0001, 0x27800000u);
    add_accumulator_cases(cases, 3, Fmt::FP16);
}

// 1 + 4096 ulp (0x3F801000) is a tie whose even neighbor is also the truncated value: RZ and RNE both give 0x3F800000.
// The three cases after it are the ones that tell the rounding modes apart.
void add_probe5(std::vector<Case>& cases) {
    const struct { uint32_t x; const char* what; uint32_t spec; } inputs[] = {
        {0x7F800001u, "+sNaN, payload only in [12:0]", 0x7F800000u},
        {0xFF801FFFu, "-sNaN, payload only in [12:0]", 0xFF800000u},
        {0x7FC01234u, "qNaN, bit 22 set", kAnyNan},
        {0x7F802000u, "+sNaN, payload only in bit 13", kAnyNan},
        {0x7F800000u, "+Inf", 0x7F800000u},
        {0x3F801000u, "1 + 4096 ulp, tie (RZ and RNE: 3F800000)", 0x3F800000u},
        {0x3F801001u, "1 + 4097 ulp (RZ: 3F800000, RNE: 3F802000)", 0x3F800000u},
        {0x3F803000u, "odd tie (RZ: 3F802000, RNE: 3F804000)", 0x3F802000u},
        {0xBF801FFFu, "negative (RZ: BF800000, RNE and RD: BF802000)", 0xBF800000u},
        {0x7F7FFFFFu, "FLT_MAX (RZ: 7F7FE000, RNE: +Inf)", 0x7F7FE000u}};
    const uint32_t one = enc(Fmt::TF32, 1.0f);
    for (const auto& in : inputs) {
        char label[112];
        std::snprintf(label, sizeof(label), "a=0x%08X * 1, %s", in.x, in.what);
        cases.push_back({5, Fmt::TF32, label, 0u, {{0, in.x, one}}, in.spec});
        std::snprintf(label, sizeof(label), "1 * b=0x%08X, %s", in.x, in.what);
        cases.push_back({5, Fmt::TF32, label, 0u, {{0, one, in.x}}, in.spec});
    }
    cases.push_back({5, Fmt::TF32, "c=0x7F800001, 0*0 (c is full FP32)", 0x7F800001u, {}, kAnyNan});
}

// ---------------------------------------------------------------------------------------------------------------------
// Host: launch
// ---------------------------------------------------------------------------------------------------------------------

constexpr int32_t kOutSentinel = static_cast<int32_t>(0xDEADBEEFu);

class DeviceBuf {
public:
    DeviceBuf(sycl::queue& q, const std::vector<int32_t>& src)
        : q_(q), n_(src.size()), p_(sycl::aligned_alloc_device<int32_t>(64, src.size(), q)) {
        if (p_ == nullptr) throw std::runtime_error("sycl::aligned_alloc_device returned nullptr");
        q_.memcpy(p_, src.data(), n_ * sizeof(int32_t)).wait_and_throw();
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

    int32_t* get() const { return p_; }
    std::vector<int32_t> read() const {
        std::vector<int32_t> dst(n_);
        q_.memcpy(dst.data(), p_, n_ * sizeof(int32_t)).wait_and_throw();
        return dst;
    }

private:
    sycl::queue& q_;
    std::size_t n_;
    int32_t* p_;
};

// The 8 dwords of one operand along the accumulation dimension: k pairs (low half first) or one TF32 value each.
void put(uint32_t (&dwords)[8], Fmt f, int k, uint32_t bits) {
    if (f == Fmt::TF32) {
        dwords[k] = bits;
    } else {
        dwords[k / 2] |= bits << (16 * (k % 2));
    }
}

template <xmx::dpas_argument_type P, intelex::fp_mode Mode>
void submit_mode(sycl::queue& q, const Operands& op) {
    const std::size_t global = (op.cases + kWgSize - 1) / kWgSize * kWgSize;
    const sycl::nd_range<1> nd{sycl::range<1>(global), sycl::range<1>(kWgSize)};
    const syclex::properties props{
        syclex::sub_group_size<1>,
        intelex::grf_size<kGrfSize>,
        intelex::fp_control<Mode>};
    q.submit([&](sycl::handler& h) {
#if defined(__clang__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wdeprecated-declarations"
#endif
        h.parallel_for(nd, props, [=](sycl::nd_item<1> it) SYCL_ESIMD_KERNEL {
            run_dpas<P>(op, it.get_global_id(0));
        });
#if defined(__clang__)
#pragma clang diagnostic pop
#endif
    }).wait_and_throw();
}

void submit_ftz_or_allow(sycl::queue& q, Fmt f, bool allow, const Operands& op) {
    constexpr auto kFtz = intelex::fp_mode::round_to_nearest | intelex::fp_mode::denorm_ftz;
    constexpr auto kAllow = intelex::fp_mode::round_to_nearest | intelex::fp_mode::denorm_allow;
    if (allow) {
        switch (f) {
            case Fmt::BF16: submit_mode<xmx::dpas_argument_type::bf16, kAllow>(q, op); break;
            case Fmt::FP16: submit_mode<xmx::dpas_argument_type::fp16, kAllow>(q, op); break;
            case Fmt::TF32: submit_mode<xmx::dpas_argument_type::tf32, kAllow>(q, op); break;
        }
    } else {
        switch (f) {
            case Fmt::BF16: submit_mode<xmx::dpas_argument_type::bf16, kFtz>(q, op); break;
            case Fmt::FP16: submit_mode<xmx::dpas_argument_type::fp16, kFtz>(q, op); break;
            case Fmt::TF32: submit_mode<xmx::dpas_argument_type::tf32, kFtz>(q, op); break;
        }
    }
}

// Runs all cases of one format in both float modes (explicit denorm_ftz vs denorm_allow) + an asymmetric matrix control.
bool run_format(sycl::queue& q, Fmt f, std::vector<Case>& all, uint32_t& scalar_ftz_out, uint32_t& scalar_allow_out) {
    std::vector<Case*> cases;
    for (Case& c : all) {
        if (c.fmt == f) cases.push_back(&c);
    }
    const std::size_t n_cases = cases.size() + 1;  // +1 asymmetric row/lane permutation control
    std::vector<int32_t> a, b, acc;
    for (const Case* c : cases) {
        uint32_t a_row[8] = {}, b_col[8] = {};
        for (const Term& t : c->terms) {
            put(a_row, f, t.k, t.a);
            put(b_col, f, t.k, t.b);
        }
        for (std::size_t i = 0; i < kADwords; ++i) a.push_back(static_cast<int32_t>(a_row[i % 8]));
        for (std::size_t i = 0; i < kBDwords; ++i) b.push_back(static_cast<int32_t>(b_col[i / 16]));
        acc.insert(acc.end(), kAccDwords, static_cast<int32_t>(c->c));
    }
    // Asymmetric matrix control (catches row/lane permutation bugs).
    const int k_dim = (f == Fmt::TF32) ? 8 : 16;
    std::vector<uint32_t> asym_expected(kAccDwords, 0u);
    for (int r = 0; r < 8; ++r) {
        uint32_t a_row[8] = {};
        for (int k = 0; k < k_dim; ++k) put(a_row, f, k, enc(f, static_cast<float>(r + 1 + (k % 3))));
        for (int dw = 0; dw < 8; ++dw) a.push_back(static_cast<int32_t>(a_row[dw]));
    }
    std::vector<uint32_t> b_mat(kBDwords, 0u);
    for (int l = 0; l < 16; ++l) {
        uint32_t b_col[8] = {};
        for (int k = 0; k < k_dim; ++k) put(b_col, f, k, enc(f, static_cast<float>((l % 5) + 1 + (k % 2))));
        for (int dw = 0; dw < 8; ++dw) b_mat[static_cast<std::size_t>(dw) * 16 + l] = b_col[dw];
    }
    for (uint32_t w : b_mat) b.push_back(static_cast<int32_t>(w));
    for (int r = 0; r < 8; ++r) {
        for (int l = 0; l < 16; ++l) {
            const float c_val = static_cast<float>(r * 16 + l) * 0.5f;
            acc.push_back(static_cast<int32_t>(f32_bits(c_val)));
            double sum = c_val;
            for (int k = 0; k < k_dim; ++k) {
                sum += static_cast<double>(r + 1 + (k % 3)) * static_cast<double>((l % 5) + 1 + (k % 2));
            }
            asym_expected[static_cast<std::size_t>(r) * 16 + l] = f32_bits(static_cast<float>(sum));
        }
    }

    const DeviceBuf a_dev(q, a), b_dev(q, b), c_dev(q, acc);
    // 0x00200000 is an FP32 subnormal: s + s = 0x00400000 when denorms allowed, 0x00000000 when FTZ.
    const DeviceBuf scalar_in_dev(q, std::vector<int32_t>(16, static_cast<int32_t>(0x00200000u)));

    bool ok = true;
    for (const bool allow : {false, true}) {
        const DeviceBuf out_dev(q, std::vector<int32_t>(acc.size(), kOutSentinel));
        const DeviceBuf scalar_out_dev(q, std::vector<int32_t>(n_cases * 16, kOutSentinel));
        const Operands op{a_dev.get(), b_dev.get(), c_dev.get(), out_dev.get(),
                          scalar_in_dev.get(), scalar_out_dev.get(), static_cast<uint32_t>(n_cases)};
        submit_ftz_or_allow(q, f, allow, op);
        const std::vector<int32_t> out = out_dev.read();
        const std::vector<int32_t> sout = scalar_out_dev.read();
        (allow ? scalar_allow_out : scalar_ftz_out) = static_cast<uint32_t>(sout[0]);
        for (std::size_t i = 0; i < cases.size(); ++i) {
            const int32_t lane0 = out[i * kAccDwords];
            (allow ? cases[i]->got_allow : cases[i]->got) = static_cast<uint32_t>(lane0);
            for (std::size_t l = 0; l < kAccDwords; ++l) {
                const int32_t v = out[i * kAccDwords + l];
                if (v == lane0 && v != kOutSentinel) continue;
                std::printf("INTEGRITY %s \"%s\" allow=%d row=%zu lane=%zu: 0x%08X, lane 0 is 0x%08X\n", fmt_name(f),
                            cases[i]->label.c_str(), allow, l / 16, l % 16, static_cast<uint32_t>(v),
                            static_cast<uint32_t>(lane0));
                ok = false;
                break;
            }
        }
        // Check asymmetric matrix control (last case).
        const std::size_t base = cases.size() * kAccDwords;
        for (std::size_t l = 0; l < kAccDwords; ++l) {
            const uint32_t got_u = static_cast<uint32_t>(out[base + l]);
            if (got_u != asym_expected[l]) {
                std::printf("INTEGRITY ASYM %s allow=%d row=%zu lane=%zu: got=0x%08X exp=0x%08X\n",
                            fmt_name(f), allow, l / 16, l % 16, got_u, asym_expected[l]);
                ok = false;
                break;
            }
        }
    }
    std::printf("CONTROL_ASYM %s ftz_scalar=0x%08X allow_scalar=0x%08X status=%s\n",
                fmt_name(f), scalar_ftz_out, scalar_allow_out, ok ? "PASS" : "FAIL");
    return ok;
}

// ---------------------------------------------------------------------------------------------------------------------
// Host: report, device gate and main
// ---------------------------------------------------------------------------------------------------------------------

void print_case(const Case& c) {
    char spec[24] = "-";
    if (c.spec && is_nan(*c.spec)) {
        std::snprintf(spec, sizeof(spec), "NaN %s", same(c.got, *c.spec) ? "MATCH" : "DIFF");
    } else if (c.spec) {
        std::snprintf(spec, sizeof(spec), "0x%08X %s", *c.spec, same(c.got, *c.spec) ? "MATCH" : "DIFF");
    }
    std::printf("P%d %s ftz=0x%08X %-6s (%+.9e) allow=0x%08X exact=0x%08X spec=%s | c=0x%08X %s\n", c.probe,
                fmt_name(c.fmt), c.got, classify(c.got), static_cast<double>(std::bit_cast<float>(c.got)), c.got_allow,
                exact_bits(c), spec, c.c, c.label.c_str());
}

uint32_t pci_device_id(const sycl::device& dev) {
    if (!dev.has(sycl::aspect::ext_intel_device_id)) return 0;
    return static_cast<uint32_t>(dev.get_info<sycl::ext::intel::info::device::device_id>());
}

// First B70 that ONEAPI_DEVICE_SELECTOR leaves visible. Results from any other GPU would be misleading.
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
    std::vector<Case> cases;
    add_controls(cases);
    add_probe1(cases);
    add_wide_range_ftz(cases, 2, Fmt::BF16, {0x0001u, 0x007Fu});
    add_probe3(cases);
    add_wide_range_ftz(cases, 4, Fmt::TF32, {0x003FFFFFu, 0x00002000u});
    add_probe5(cases);

    const auto on_async_error = [](sycl::exception_list errors) {
        for (const std::exception_ptr& e : errors) std::rethrow_exception(e);
    };
    sycl::queue queue(find_b70(), on_async_error, sycl::property_list{sycl::property::queue::in_order()});

    bool ok = true;
    uint32_t sftz = 0, sallow = 0;
    for (const Fmt f : kFormats) ok &= run_format(queue, f, cases, sftz, sallow);
    std::printf("SCALAR_FTZ_CONTROL ftz=0x%08X allow=0x%08X (input 0x00200000 + 0x00200000; expected 0x00000000 vs 0x00400000)\n",
                sftz, sallow);

    for (int probe = 0; probe <= 5; ++probe) {
        int n = 0, with_spec = 0, match = 0, mode_dependent = 0;
        for (const Case& c : cases) {
            if (c.probe != probe) continue;
            print_case(c);
            ++n;
            with_spec += c.spec.has_value();
            match += c.spec && same(c.got, *c.spec);
            mode_dependent += !same(c.got, c.got_allow);
            if (probe == 0) ok &= same(c.got, *c.spec) && same(c.got_allow, *c.spec);
        }
        std::printf("SUMMARY P%d cases=%d spec_match=%d/%d float_mode_dependent=%d\n", probe, n, match, with_spec,
                    mode_dependent);
    }

    if (!ok) {
        std::printf("B70_DPAS_CANARY_FAIL integrity\n");
        return 1;
    }
    std::printf("B70_DPAS_CANARY_DONE probes=5\n");
    return 0;
}

}  // namespace b70_dpas_canary

int main() {
    std::fesetenv(FE_DFL_ENV);  // the exact column needs FP32 subnormals, which startup code may have set to flush
    try {
        return b70_dpas_canary::run();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "B70_DPAS_CANARY_ERROR %s\n", e.what());
    }
    return 2;
}
