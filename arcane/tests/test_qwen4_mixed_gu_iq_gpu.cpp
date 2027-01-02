// GPU test of the I-quant stages of the mixed MoE gate/up (b70::qwen4_mixed_gu::StageIqKernel) against ikc_iq_lut.c, an
// independent C99 reference. Like test_qwen4_mixed_gu_cpu.cpp this compiles the real header: the guard below keeps only
// the host policy and the I-quant kernels of qwen4_graph.hpp, so the code under test is not a copy and builds quickly.
// Every ordered pair of two different types with at least one of IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S, the rest being Q4_K
// and Q3_K. The K-quant stage here is a plain stand-in; StageKernel has its own test, test_qwen4_mixed_gu_gpu.cpp.
//
// Reference: unpacked ikc_iq_lut_ref.tar.gz (kept outside this repo). Pinned SHA-256 of its members:
//   ikc_iq_lut.c:        22a7b726efa8cec7ae38ca76b20ed8c643aa65e02b20291e7d65635ee1fbd77c
//   ikc_iq_lut.h:        ca3b71b07b587765355c7a10d60335f764b3f207abcc8f5bec7e8995ecd87dc2
//   ikc_iq_lut_tables.h: 3346e3647490662ca6f5dcc9800ad283389b09e0b904e44a120d965e82a54a3a
// Verify with `sha256sum $REF/ikc_iq_lut.c $REF/ikc_iq_lut.h $REF/ikc_iq_lut_tables.h` before building the reference object.
//
// From the repository root, with REF the directory of the unpacked reference:
//   gcc -std=c99 -O2 -ffp-contract=off -c $REF/ikc_iq_lut.c -o /tmp/ikc_iq_lut.o
//   icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -std=c++20 -O2 -fp-model=precise -ffp-contract=off
//     -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Iarcane/include/runtime -Iarcane/include/loaders
//     -Iarcane/include/kernels/quant -I$REF arcane/tests/test_qwen4_mixed_gu_iq_gpu.cpp /tmp/ikc_iq_lut.o -o <exe>
#define B70_QWEN4_MIXED_GU_IQ_ONLY 1
#include "../src/models/qwen4_graph.hpp"
#include "ikc_iq_lut.h"

#include <algorithm>
#include <bit>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace b70;
namespace mg = b70::qwen4_mixed_gu;

static_assert(int(GGML_IQ2_XS) == IKC_GGML_TYPE_IQ2_XS && int(GGML_IQ2_S) == IKC_GGML_TYPE_IQ2_S &&
              int(GGML_IQ3_XXS) == IKC_GGML_TYPE_IQ3_XXS && int(GGML_IQ3_S) == IKC_GGML_TYPE_IQ3_S);

constexpr double EPS = 0x1p-24;
constexpr uint32_t CANARY = 0x7FC0BEEFu;   // a NaN, so that a skipped output cannot pass
constexpr size_t GUARD = 64;

struct Case {
    const char* name;
    int M, top_k, ff, K, n_exp, lo, hi;
    bool edge;   // extreme block scales, one per row
};
constexpr Case cases[] = {
    {"full tiles", 1, 8, 64, 512, 8, 0, 8, false},
    {"odd ff, TP slice", 3, 7, 37, 2048, 6, 1, 5, false},   // 21 * 19 sub-group jobs: neither R nor the work-group divides
    {"one row", 1, 1, 1, 256, 1, 0, 1, false},              // 7 of the 8 sub-groups retire after the barrier
    {"edge scales", 2, 5, 23, 768, 4, 0, 4, true},
};

struct Args {
    const uint8_t* W;
    const float* X;
    const int32_t* ids;
    float* act;
    size_t rb, eb;
};

// ---- K-quant stand-in: one work-item per row, element order, same stage contract as StageKernel ----

template <uint32_t WType>
inline float kq_value(const uint8_t* blk, int i) {
    if constexpr (WType == GGML_Q3_K) {
        return dequant_k23_value<GGML_Q3_K>(blk, i);
    } else {
        static_assert(WType == GGML_Q4_K);
        uint8_t sc = 0, mn = 0;
        get_scale_min_k4(i / 32, blk + 4, sc, mn);
        const int q = (blk[16 + (i / 64) * 32 + i % 32] >> (4 * ((i / 32) & 1))) & 15;
        return f16_bits_to_f32(rd_u16(blk)) * static_cast<float>(sc) * static_cast<float>(q) -
               f16_bits_to_f32(rd_u16(blk + 2)) * static_cast<float>(mn);
    }
}

template <uint32_t WType, bool UP_SILU>
void launch_kq(sycl::queue& q, const Args& a, const Case& c) {
    const int top_k = c.top_k, ff = c.ff, K = c.K, lo = c.lo, hi = c.hi;
    const size_t bb = ggml_block_bytes(WType);   // it can throw, so not in the kernel
    q.parallel_for(sycl::range<1>(static_cast<size_t>(c.M) * top_k * ff), [=](sycl::id<1> id) {
        const size_t out = id[0], mk = out / static_cast<size_t>(ff), row = out % static_cast<size_t>(ff);
        const int eid = a.ids[mk];
        if (eid < lo || eid >= hi) {
            if constexpr (!UP_SILU) a.act[out] = 0.0f;
            return;
        }
        const uint8_t* w = a.W + static_cast<size_t>(eid - lo) * a.eb + row * a.rb;
        const float* x = a.X + mk / static_cast<size_t>(top_k) * static_cast<size_t>(K);
        float v = 0.0f;
        for (int k = 0; k < K; ++k)
            v = mac(v, kq_value<WType>(w + static_cast<size_t>(k / 256) * bb, k % 256), x[k]);
        if constexpr (UP_SILU) {
            const float gv = a.act[out];
            a.act[out] = (gv / (1.0f + sycl::exp(-gv))) * v;
        } else {
            a.act[out] = v;
        }
    });
}

template <bool UP_SILU>
void launch(sycl::queue& q, uint32_t type, const Args& a, const Case& c) {
    auto iq = [&](auto tag) {
        mg::launch_iq_stage<decltype(tag)::value, UP_SILU>(q, a.W, a.X, a.ids, a.act, c.M, c.top_k, c.ff, c.K, c.lo, c.hi, a.rb, a.eb);
    };
    switch (type) {
        case GGML_IQ2_XS:  iq(std::integral_constant<uint32_t, GGML_IQ2_XS>{});  break;
        case GGML_IQ2_S:   iq(std::integral_constant<uint32_t, GGML_IQ2_S>{});   break;
        case GGML_IQ3_XXS: iq(std::integral_constant<uint32_t, GGML_IQ3_XXS>{}); break;
        case GGML_IQ3_S:   iq(std::integral_constant<uint32_t, GGML_IQ3_S>{});   break;
        case GGML_Q4_K:    launch_kq<GGML_Q4_K, UP_SILU>(q, a, c); break;
        case GGML_Q3_K:    launch_kq<GGML_Q3_K, UP_SILU>(q, a, c); break;
        default: throw std::logic_error("no stage for this type");
    }
}

// ---- host ----

void must(ikc_status_t st) {
    if (st != IKC_OK) throw std::runtime_error(std::string("reference: ") + ikc_status_str(st));
}

struct Bank {
    uint32_t type;
    size_t rb, eb;
    std::vector<uint8_t> raw;
    std::vector<float> f32;   // engine decode; equal to the reference decode for the I-quants
};

// Random codes, signs and sub-scales. Block scales keep |weight| near 0.05, or walk through the extreme finite halves.
Bank make_bank(uint32_t t, const Case& c, int phase, std::mt19937& rng) {
    constexpr uint16_t edge[] = {0x0000, 0x7bff, 0x0001, 0x9000, 0x8000, 0x03ff, 0xfbff, 0x0400, 0x8001, 0x1000};
    constexpr uint8_t nibbles[] = {0x00, 0xff, 0x0f, 0xf0};
    Bank w;
    w.type = t;
    w.rb = ggml_row_bytes(t, static_cast<uint64_t>(c.K));
    w.eb = w.rb * static_cast<size_t>(c.ff);
    const size_t rows = static_cast<size_t>(c.n_exp) * c.ff, nb = static_cast<size_t>(c.K) / 256, bb = ggml_block_bytes(t);
    w.raw.resize(rows * w.rb);
    w.f32.resize(rows * c.K);
    for (auto& v : w.raw) v = static_cast<uint8_t>(rng());
    std::uniform_real_distribution<float> jitter(0.75f, 1.25f);
    for (size_t i = 0; i < rows * nb; ++i) {
        uint8_t* b = w.raw.data() + i * bb;
        auto put = [&](size_t off, uint16_t h) {
            b[off] = static_cast<uint8_t>(h & 255);
            b[off + 1] = static_cast<uint8_t>(h >> 8);
        };
        if (t == GGML_Q4_K) {
            put(0, ikc_fp32_to_fp16(2.0e-4f * jitter(rng)));
            put(2, ikc_fp32_to_fp16(1.5e-3f * jitter(rng)));
        } else if (t == GGML_Q3_K) {
            put(108, ikc_fp32_to_fp16(1.0e-3f * jitter(rng)));
        } else if (!c.edge) {
            put(0, ikc_fp32_to_fp16(6.0e-4f * jitter(rng)));
        } else {
            put(0, edge[(i / nb + static_cast<size_t>(phase)) % std::size(edge)]);
            for (size_t s = 0; s < 8; ++s) {
                const uint8_t n = nibbles[(i + s) % 4];
                if (t == GGML_IQ2_XS) b[66 + s] = n;
                else if (t == GGML_IQ2_S) b[74 + s] = n;
                else if (t == GGML_IQ3_XXS) b[69 + 4 * s] = static_cast<uint8_t>((b[69 + 4 * s] & 15) | (n & 0xf0));
                else if (s < 4) b[106 + s] = n;
            }
        }
    }
    for (size_t r = 0; r < rows; ++r) {
        float* f = w.f32.data() + r * c.K;
        dequant_row(t, w.raw.data() + r * w.rb, f, c.K);
        if (!mg::is_iq_lut_type(t)) continue;
        std::vector<float> ref(static_cast<size_t>(c.K));
        must(ikc_dequantize_row_iq(static_cast<int>(t), w.raw.data() + r * w.rb, ref.data(), ref.size()));
        if (std::memcmp(ref.data(), f, ref.size() * sizeof(float)) != 0)
            throw std::runtime_error(std::string(ggml_type_name(t)) + ": dequant_row differs from the reference");
    }
    return w;
}

struct Dot { float v; double tol; };

// Reference dot product and the rounding bound of a device one: n * eps * sum |w x|.
Dot ref_dot(const Bank& w, size_t row, const float* x, int K) {
    const float* f = w.f32.data() + row * static_cast<size_t>(K);
    double sum = 0.0, mag = 0.0;
    for (int k = 0; k < K; ++k) {
        sum += static_cast<double>(f[k]) * x[k];
        mag += std::abs(static_cast<double>(f[k]) * x[k]);
    }
    const bool iq = mg::is_iq_lut_type(w.type);
    Dot d{static_cast<float>(sum), ((iq ? K / 16 : K) + 24) * EPS * mag};
    if (iq) must(ikc_vec_dot_iq_f32(static_cast<int>(w.type), w.raw.data() + row * w.rb, x, static_cast<size_t>(K), &d.v));
    return d;
}

struct DeviceMem {
    sycl::queue& q;
    std::vector<void*> ptrs;
    explicit DeviceMem(sycl::queue& queue, size_t reserve_ptrs) : q(queue) { ptrs.reserve(reserve_ptrs); }
    template <class T>
    T* copy(const T* src, size_t n) {
        T* p = sycl::malloc_device<T>(n, q);
        if (!p) throw std::runtime_error("device allocation failed");
        try {
            ptrs.push_back(p);
        } catch (...) {
            sycl::free(p, q);
            throw;
        }
        q.memcpy(p, src, n * sizeof(T)).wait_and_throw();
        return p;
    }
    ~DeviceMem() noexcept {
        try {
            q.wait();
        } catch (...) {
            // Unconfirmed queue drain: host DMA buffers outlive this destructor only until the caller frame unwinds.
            // Terminate immediately so potentially in-flight transfers can never write into freed host/device memory.
            std::fprintf(stderr, "FATAL: DeviceMem queue drain failed; aborting to avoid host DMA UAF\n");
            std::fflush(stderr);
            std::_Exit(1);
        }
        for (void* p : ptrs) {
            try {
                sycl::free(p, q);
            } catch (...) {
            }
        }
    }
};

bool run_case(sycl::queue& q, uint32_t gt, uint32_t ut, const Case& c) {
    std::mt19937 rng(gt * 1000003u + ut * 101u + static_cast<uint32_t>(&c - cases));
    const size_t ff = static_cast<size_t>(c.ff), K = static_cast<size_t>(c.K);
    const size_t slots = static_cast<size_t>(c.M) * c.top_k, rows = slots * ff;
    const Bank gate = make_bank(gt, c, 0, rng), up = make_bank(ut, c, 3, rng);

    std::uniform_real_distribution<float> ux(-1.0f, 1.0f);
    std::vector<float> x(static_cast<size_t>(c.M) * K);
    for (float& v : x) v = ux(rng);
    std::vector<int32_t> ids(slots);
    for (auto& id : ids) id = static_cast<int32_t>(rng() % static_cast<uint32_t>(c.n_exp));
    const int32_t forced[] = {c.lo, c.hi - 1, -1, c.hi, c.lo - 1, INT_MIN, INT_MAX};   // the last five are not ours
    if (slots > 1) std::copy_n(forced, std::min(slots, std::size(forced)), ids.begin());

    // Declared before DeviceMem so reverse destruction drains the queue in ~DeviceMem before these host buffers die.
    std::vector<float> raw_gate(rows + GUARD), got(rows + GUARD);
    const std::vector<uint32_t> fill(rows + GUARD, CANARY);
    DeviceMem mem{q, 5};   // reserves all 5 device pointers below so ptrs never reallocates or throws in copy()
    float* act = reinterpret_cast<float*>(mem.copy(fill.data(), fill.size()));
    const float* dx = mem.copy(x.data(), x.size());
    const int32_t* dids = mem.copy(ids.data(), ids.size());
    auto args = [&](const Bank& w) {   // as a TP rank does, upload only experts [lo, hi)
        return Args{mem.copy(w.raw.data() + static_cast<size_t>(c.lo) * w.eb, static_cast<size_t>(c.hi - c.lo) * w.eb),
                    dx, dids, act, w.rb, w.eb};
    };
    const Args ga = args(gate), ua = args(up);
    launch<false>(q, gt, ga, c);
    q.memcpy(raw_gate.data(), act, raw_gate.size() * sizeof(float));
    launch<true>(q, ut, ua, c);
    q.memcpy(got.data(), act, got.size() * sizeof(float));
    q.wait_and_throw();

    const bool both_iq = mg::is_iq_lut_type(gt) && mg::is_iq_lut_type(ut);
    size_t bad = 0, owned = 0, live = 0;
    double worst = 0.0;   // error / bound
    auto compare = [&](float g, double ref, double tol) {
        const double e = std::abs(static_cast<double>(g) - ref);
        if (!(e <= tol)) ++bad;   // also counts NaN
        else worst = std::max(worst, e / tol);
    };
    std::vector<float> ref(ff);
    for (size_t mk = 0; mk < slots; ++mk) {
        const int eid = ids[mk];
        if (eid < c.lo || eid >= c.hi) {
            for (size_t r = 0; r < ff; ++r)
                bad += std::bit_cast<uint32_t>(raw_gate[mk * ff + r]) != 0u || std::bit_cast<uint32_t>(got[mk * ff + r]) != 0u;
            continue;
        }
        const float* xm = x.data() + mk / static_cast<size_t>(c.top_k) * K;
        const size_t e = static_cast<size_t>(eid);
        if (both_iq) {
            const ikc_mixed_gate_up_desc d{static_cast<int>(gt), gate.raw.data() + e * gate.eb, gate.rb,
                                           static_cast<int>(ut), up.raw.data() + e * up.eb, up.rb, K, ff};
            must(ikc_swiglu_mixed_gate_up_f32(&d, xm, ref.data()));
        }
        for (size_t r = 0; r < ff; ++r) {
            const Dot g = ref_dot(gate, e * ff + r, xm, c.K), u = ref_dot(up, e * ff + r, xm, c.K);
            const double s = std::abs(static_cast<double>(ikc_silu_f32(g.v))), au = std::abs(static_cast<double>(u.v));
            if (!both_iq) ref[r] = ikc_silu_f32(g.v) * u.v;   // the reference has no K-quants
            compare(raw_gate[mk * ff + r], g.v, g.tol + 1e-30);
            // |silu'| < 1.1; 16 eps covers exp, the division and the product.
            compare(got[mk * ff + r], ref[r], 1.1 * g.tol * (au + u.tol) + s * u.tol + 16 * EPS * s * au + 1e-30 * (1.0 + au));
            ++owned;
            live += std::abs(ref[r]) > 1e-3f;
        }
    }
    for (size_t i = rows; i < rows + GUARD; ++i)
        bad += std::bit_cast<uint32_t>(got[i]) != CANARY || std::bit_cast<uint32_t>(raw_gate[i]) != CANARY;
    const bool ok = bad == 0 && owned > 0 && (live > 0 || rows == 1);
    std::printf("%s gate=%-7s up=%-7s %-17s rows=%zu owned=%zu live=%zu bad=%zu err/bound=%.3f\n", ok ? "PASS" : "FAIL",
                ggml_type_name(gt), ggml_type_name(ut), c.name, rows, owned, live, bad, worst);
    return ok;
}

} // namespace

int main() {
    try {
        sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
        std::printf("device: %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        constexpr uint32_t types[] = {GGML_IQ2_XS, GGML_IQ2_S, GGML_IQ3_XXS, GGML_IQ3_S, GGML_Q4_K, GGML_Q3_K};
        int runs = 0, fails = 0;
        for (uint32_t g : types)
            for (uint32_t u : types) {
                if (g == u || !(mg::is_iq_lut_type(g) || mg::is_iq_lut_type(u))) continue;
                for (const Case& c : cases) {
                    ++runs;
                    fails += !run_case(q, g, u, c);
                }
            }
        std::printf("QWEN4_MIXED_GU_IQ_GPU %s: %d runs, %d failures\n", fails ? "FAIL" : "PASS", runs, fails);
        return fails ? 1 : 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "QWEN4_MIXED_GU_IQ_GPU FAIL: %s\n", e.what());
        return 1;
    }
}
