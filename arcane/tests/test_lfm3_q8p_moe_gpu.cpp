// Wave-LFM1: decoupled standalone GPU test for arcane/src/models/lfm3_q8p_moe.hpp.
// Includes ONLY lfm3_q8p_moe.hpp + standard C++ / <sycl/sycl.hpp> (no xe2_gemv / xe2_ops / lfm3_graph), so AOT ocloc links fast.
//
// Commands (run from /home/steve/llm-optimizations/arcane, Card 0):
//   INCS="-Iinclude -Iinclude/runtime -Iinclude/loaders -Iinclude/kernels/dpas -Iinclude/kernels/moe -Iinclude/kernels/attention -Iinclude/kernels/ssm -Iinclude/kernels/norm_hc -Iinclude/kernels/quant -Iinclude/kernels/sampling"
//   Syntax-only check:
//     icpx -fsycl -std=c++20 -fsyntax-only -Wall -Wextra -Werror $INCS tests/test_lfm3_q8p_moe_gpu.cpp
//   AOT build (intel_gpu_bmg_g31 target drives ocloc for bmg-g31):
//     icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31 -std=c++20 -O3 -Wall -Wextra -Werror -Wno-overriding-option -Wno-pass-failed -Wno-deprecated-declarations -fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -mavx2 -mfma -fno-math-errno $INCS tests/test_lfm3_q8p_moe_gpu.cpp -ldl -pthread -o /tmp/test_lfm3_q8p_moe_gpu
//   (spir64_gen equivalent AOT target flags: -fsycl-targets=spir64_gen -Xs "-device bmg-g31")
//   Run:
//     ONEAPI_DEVICE_SELECTOR=level_zero:0 ZE_ENABLE_PCI_ID_DEVICE_ORDER=1 timeout 60 /tmp/test_lfm3_q8p_moe_gpu

#include "../src/models/lfm3_q8p_moe.hpp"

#include <sycl/sycl.hpp>

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <map>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace m = b70::lfm3::q8p_moe;
using Clock = std::chrono::steady_clock;

int g_checks = 0;
int g_failures = 0;
int g_skipped = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) {
        ++g_failures;
        if (g_failures <= 50) std::cerr << "FAIL: " << what << "\n";
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Incompressible PRNG (splitmix64 + xorshift64* + murmur3 finalizer for mixing)
// ---------------------------------------------------------------------------------------------------------------------
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint64_t next_u64() {
        uint64_t x = s;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        s = x;
        uint64_t z = x * 0x2545F4914F6CDD1Dull;
        z ^= z >> 33;  // murmur3 fmix64 tail avalanche
        return z;
    }
    uint8_t next_u8() { return static_cast<uint8_t>(next_u64() & 0xFFu); }
    uint16_t next_u16() { return static_cast<uint16_t>(next_u64() & 0xFFFFu); }
    float next_float_sym(float scale) {  // in [-scale, scale], no NaN/Inf, 24 random mantissa bits
        const uint32_t u = static_cast<uint32_t>(next_u64() >> 40);  // 24 bits
        return (static_cast<float>(u) * (1.0f / 8388607.0f) - 1.0f) * scale;
    }
};

float half_bits_to_float(uint16_t h) {
    const uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (mant == 0) {
            bits = sign;
        } else {
            int e = -14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                --e;
            }
            bits = sign | (static_cast<uint32_t>(e + 127) << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7F800000u | (mant << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    return std::bit_cast<float>(bits);
}

// Random finite FP16 scale (exponent field != 31 so never Inf/NaN); `normal_only` restricts to moderate normals.
uint16_t random_finite_scale(Rng& rng, bool normal_only) {
    if (normal_only) {
        const uint16_t sign = static_cast<uint16_t>(rng.next_u64() & 1u) << 15;
        const uint16_t exp = static_cast<uint16_t>(12u + (rng.next_u64() % 6u));  // 2^-3 .. 2^2
        const uint16_t mant = static_cast<uint16_t>(rng.next_u64() & 0x3FFu);
        return static_cast<uint16_t>(sign | (exp << 10) | mant);
    }
    uint16_t sc = rng.next_u16();
    if ((sc & 0x7C00u) == 0x7C00u) sc = static_cast<uint16_t>(sc ^ 0x0400u);  // clear exponent top bit -> exp 15
    return sc;
}

size_t q80_bytes(int N, int K) { return size_t(N) * size_t(K / 32) * m::kBlockBytes; }

void fill_q80_block(uint8_t* blk, Rng& rng, bool normal_only, bool special_scales) {
    uint16_t sc = random_finite_scale(rng, normal_only);
    if (special_scales) {
        switch (rng.next_u64() & 15u) {
            case 0: sc = 0x8000u; break;  // -0.0f
            case 1: sc = 0x0001u; break;  // smallest positive FP16 subnormal
            case 2: sc = 0x8001u; break;  // smallest negative FP16 subnormal
            case 3: sc = 0x03FFu; break;  // largest positive FP16 subnormal
            default: break;
        }
    }
    blk[0] = static_cast<uint8_t>(sc & 0xFFu);
    blk[1] = static_cast<uint8_t>(sc >> 8);
    for (int i = 0; i < 32; ++i) blk[2 + i] = rng.next_u8();
}

void fill_q80_matrix(std::vector<uint8_t>& raw, int N, int K, Rng& rng, bool normal_only = true,
                     bool special_scales = false) {
    raw.resize(q80_bytes(N, K));
    const size_t nb = size_t(N) * size_t(K / 32);
    for (size_t b = 0; b < nb; ++b) fill_q80_block(raw.data() + b * m::kBlockBytes, rng, normal_only, special_scales);
}

// ---------------------------------------------------------------------------------------------------------------------
// Device buffer RAII (explicit 64-byte aligned pointer over a context/device allocation)
// ---------------------------------------------------------------------------------------------------------------------
struct DevMem {
    sycl::context ctx;
    void* raw = nullptr;
    void* ptr = nullptr;
    size_t bytes = 0;

    DevMem(sycl::queue& q, size_t nbytes) : ctx(q.get_context()), bytes(nbytes) {
        raw = sycl::malloc_device(nbytes + 128, q.get_device(), ctx);
        if (!raw) throw std::bad_alloc();
        const uintptr_t p = reinterpret_cast<uintptr_t>(raw);
        ptr = reinterpret_cast<void*>((p + 63u) & ~uintptr_t(63u));
    }
    DevMem(const DevMem&) = delete;
    DevMem& operator=(const DevMem&) = delete;
    ~DevMem() {
        if (raw) sycl::free(raw, ctx);
    }
    template <typename T>
    T* as() {
        return static_cast<T*>(ptr);
    }
    template <typename T>
    const T* as() const {
        return static_cast<const T*>(ptr);
    }
};

// ---------------------------------------------------------------------------------------------------------------------
// Exact FP32 MoE CPU oracle replicating lfm3_q8p_moe.hpp's documented arithmetic:
//   16 lanes; lane l of block b gets p0 = fma(w[2l], x[2l], -0.0f), p1 = fma(w[2l+1], x[2l+1], -0.0f),
//   s = p0 + p1, acc[l] = fma(d_b, s, acc[l]); halving sum strides 8, 4, 2, 1; swiglu = div_ieee(g, 1 + exp_simt(-g)) * u.
// Raw -0.0f is preserved (no +0.0f canonicalization in swiglu / exact DownReduce). Only device es::exp2 vs host std::exp2
// implementation rounding can perturb a few ULPs; M>=2 exact vs M=1 GPU is memcmp-0.
// ---------------------------------------------------------------------------------------------------------------------
float exp_simt_cpu(float x) {
    const float log2e = std::bit_cast<float>(0x3FB8AA3Bu);
    const float ln2hi = std::bit_cast<float>(0xBF317200u);
    const float ln2lo = std::bit_cast<float>(0xB5BFBE8Eu);
    const float w = std::trunc(x * log2e);
    const float f = std::fma(w, ln2lo, std::fma(w, ln2hi, x));
    float r = std::exp2(w) * std::exp2(f * log2e);
    if (x < std::bit_cast<float>(0xC2D20000u)) r = 0.0f;
    if (x > std::bit_cast<float>(0x42D20000u)) r = std::numeric_limits<float>::infinity();
    return r;
}

float swiglu_cpu(float g, float u) {
    const float den = 1.0f + exp_simt_cpu(-g);
    const float a = g / den;  // IEEE-754 round-to-nearest float division
    return a * u;             // raw -0.0f stays (gate=0, up=-1 -> -0.0f)
}

float dot_q8p_exact(const uint8_t* mat, int N, int K, int row, const float* x) {
    float acc[16] = {};
    const uint8_t* const rq = mat + m::q8p_code_offset(K, size_t(row), 0);
    for (int b = 0; b < K / 32; ++b) {
        const size_t soff = m::q8p_scale_offset(N, K, size_t(row), size_t(b));
        uint16_t sb = 0;
        std::memcpy(&sb, mat + soff, 2);
        const float d = half_bits_to_float(sb);
        const int8_t* const q = reinterpret_cast<const int8_t*>(rq + size_t(b) * 32);
        const float* const xb = x + b * 32;
        for (int l = 0; l < 16; ++l) {
            const float p0 = std::fma(static_cast<float>(q[2 * l]), xb[2 * l], -0.0f);
            const float p1 = std::fma(static_cast<float>(q[2 * l + 1]), xb[2 * l + 1], -0.0f);
            acc[l] = std::fma(d, p0 + p1, acc[l]);
        }
    }
    float v8[8], v4[4], v2[2];
    for (int i = 0; i < 8; ++i) v8[i] = acc[i] + acc[i + 8];
    for (int i = 0; i < 4; ++i) v4[i] = v8[i] + v8[i + 4];
    for (int i = 0; i < 2; ++i) v2[i] = v4[i] + v4[i + 2];
    return v2[0] + v2[1];
}

void cpu_moe_exact(const uint8_t* gate_p, const uint8_t* up_p, const uint8_t* down_p, int n_experts, int ff_exp,
                   int n_embd, int top_k, int M, const float* x, const int32_t* ids, const float* wts,
                   float* out) {
    const size_t gate_bytes = m::q8p_expert_bytes(ff_exp, n_embd);
    const size_t down_bytes = m::q8p_expert_bytes(n_embd, ff_exp);

    struct Task {
        int m, eid;
        std::vector<float> act, down;
    };
    std::vector<Task> tasks;
    std::map<std::pair<int, int>, int> lookup;
    std::vector<int> slot_task(size_t(M) * size_t(top_k), -1);
    for (int mi = 0; mi < M; ++mi) {
        for (int s = 0; s < top_k; ++s) {
            const size_t slot = size_t(mi) * size_t(top_k) + size_t(s);
            const int eid = ids[slot];
            if (eid < 0 || eid >= n_experts) continue;
            const auto key = std::make_pair(mi, eid);
            auto it = lookup.find(key);
            if (it == lookup.end()) {
                const int idx = static_cast<int>(tasks.size());
                lookup.emplace(key, idx);
                tasks.push_back(Task{mi, eid, std::vector<float>(size_t(ff_exp)), std::vector<float>(size_t(n_embd))});
                slot_task[slot] = idx;
            } else {
                slot_task[slot] = it->second;
            }
        }
    }

    const size_t nt = std::min<size_t>(16, std::max(1u, std::thread::hardware_concurrency()));
    if (nt <= 1 || tasks.size() < 2) {
        for (size_t t = 0; t < tasks.size(); ++t) {
            Task& tk = tasks[t];
            const float* xm = x + size_t(tk.m) * size_t(n_embd);
            const uint8_t* g = gate_p + size_t(tk.eid) * gate_bytes;
            const uint8_t* u = up_p + size_t(tk.eid) * gate_bytes;
            const uint8_t* d = down_p + size_t(tk.eid) * down_bytes;
            for (int r = 0; r < ff_exp; ++r)
                tk.act[size_t(r)] = swiglu_cpu(dot_q8p_exact(g, ff_exp, n_embd, r, xm),
                                              dot_q8p_exact(u, ff_exp, n_embd, r, xm));
            for (int n = 0; n < n_embd; ++n)
                tk.down[size_t(n)] = dot_q8p_exact(d, n_embd, ff_exp, n, tk.act.data());
        }
    } else {
        std::atomic<size_t> next{0};
        auto worker = [&]() {
            for (;;) {
                const size_t t = next.fetch_add(1);
                if (t >= tasks.size()) break;
                Task& tk = tasks[t];
                const float* xm = x + size_t(tk.m) * size_t(n_embd);
                const uint8_t* g = gate_p + size_t(tk.eid) * gate_bytes;
                const uint8_t* u = up_p + size_t(tk.eid) * gate_bytes;
                const uint8_t* d = down_p + size_t(tk.eid) * down_bytes;
                for (int r = 0; r < ff_exp; ++r)
                    tk.act[size_t(r)] = swiglu_cpu(dot_q8p_exact(g, ff_exp, n_embd, r, xm),
                                                  dot_q8p_exact(u, ff_exp, n_embd, r, xm));
                for (int n = 0; n < n_embd; ++n)
                    tk.down[size_t(n)] = dot_q8p_exact(d, n_embd, ff_exp, n, tk.act.data());
            }
        };
        std::vector<std::thread> pool;
        pool.reserve(nt - 1);
        for (size_t i = 0; i + 1 < nt; ++i) pool.emplace_back(worker);
        worker();
        for (auto& th : pool) th.join();
    }

    for (int mi = 0; mi < M; ++mi) {
        for (int n = 0; n < n_embd; ++n) {
            float sum = 0.0f;
            for (int s = 0; s < top_k; ++s) {
                const size_t slot = size_t(mi) * size_t(top_k) + size_t(s);
                const int ti = slot_task[slot];
                if (ti < 0) continue;
                sum = std::fma(wts[slot], tasks[size_t(ti)].down[size_t(n)], sum);
            }
            out[size_t(mi) * size_t(n_embd) + size_t(n)] = sum;  // exact DownReduce stores raw sum (-0.0f preserved)
        }
    }
}

// ---------------------------------------------------------------------------------------------------------------------
// Comparison stats
// ---------------------------------------------------------------------------------------------------------------------
struct CmpStats {
    size_t words = 0;
    size_t word_mismatches = 0;  // 32-bit memcmp-style mismatches
    size_t nonfinite = 0;        // NaN/Inf in GPU output
    uint64_t max_ulp = 0;
    double relL2 = 0.0;
    double max_abs = 0.0;
    double ref_max_abs = 0.0;
};

uint32_t mono_bits(uint32_t u) { return (u & 0x80000000u) ? (0x80000000u - (u & 0x7FFFFFFFu)) : (u | 0x80000000u); }

CmpStats compare_f32(const float* got, const float* ref, size_t n) {
    CmpStats s;
    s.words = n;
    double diff2 = 0.0, ref2 = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const uint32_t ug = std::bit_cast<uint32_t>(got[i]);
        const uint32_t ur = std::bit_cast<uint32_t>(ref[i]);
        if (ug != ur) ++s.word_mismatches;
        if (!std::isfinite(got[i])) ++s.nonfinite;
        if (std::isfinite(got[i]) && std::isfinite(ref[i])) {
            const uint32_t mg = mono_bits(ug), mr = mono_bits(ur);
            const uint64_t ulp = mg > mr ? uint64_t(mg - mr) : uint64_t(mr - mg);
            if (ulp > s.max_ulp) s.max_ulp = ulp;
        }
        const double d = double(got[i]) - double(ref[i]);
        const double r = double(ref[i]);
        diff2 += d * d;
        ref2 += r * r;
        const double ad = std::fabs(d);
        if (ad > s.max_abs) s.max_abs = ad;
        if (std::fabs(r) > s.ref_max_abs) s.ref_max_abs = std::fabs(r);
    }
    s.relL2 = ref2 > 0.0 ? std::sqrt(diff2 / ref2) : (diff2 > 0.0 ? 1.0 : 0.0);
    return s;
}

bool exact_oracle_pass(const CmpStats& s) {
    // 0-ULP bitwise, or tight FP32 rounding allowance for device es::exp2 vs host std::exp2 last-ULP differences.
    const bool tol_ok = s.relL2 <= 1e-6 && s.max_abs <= 1e-4 * std::max(s.ref_max_abs, 1e-30);
    return s.nonfinite == 0 && (s.word_mismatches == 0 || tol_ok);
}

size_t byte_diffs(const uint8_t* a, const uint8_t* b, size_t n) {
    size_t d = 0;
    for (size_t i = 0; i < n; ++i)
        if (a[i] != b[i]) ++d;
    return d;
}

// ---------------------------------------------------------------------------------------------------------------------
// Bank holder (packed Q8_0_P on host for oracle + on device for kernels)
// ---------------------------------------------------------------------------------------------------------------------
struct Bank {
    int n_experts = 0, ff = 0, K = 0;
    std::vector<uint8_t> gate_h, up_h, down_h;
    std::unique_ptr<DevMem> gate_d, up_d, down_d;

    Bank(sycl::queue& q, int ne, int ff_exp, int n_embd, uint64_t seed, bool normal_only = true,
         bool special_scales = false, bool keep_host = true)
        : n_experts(ne), ff(ff_exp), K(n_embd) {
        const size_t eb = m::q8p_expert_bytes(ff_exp, n_embd);
        const size_t deb = m::q8p_expert_bytes(n_embd, ff_exp);
        gate_h.resize(size_t(ne) * eb);
        up_h.resize(size_t(ne) * eb);
        down_h.resize(size_t(ne) * deb);
        Rng rng(seed);
        std::vector<uint8_t> raw_g, raw_u, raw_d;
        for (int e = 0; e < ne; ++e) {
            fill_q80_matrix(raw_g, ff_exp, n_embd, rng, normal_only, special_scales);
            fill_q80_matrix(raw_u, ff_exp, n_embd, rng, normal_only, special_scales);
            fill_q80_matrix(raw_d, n_embd, ff_exp, rng, normal_only, special_scales);
            m::pack_q8_0_to_q8_0_p_cpu(raw_g.data(), gate_h.data() + size_t(e) * eb, ff_exp, n_embd);
            m::pack_q8_0_to_q8_0_p_cpu(raw_u.data(), up_h.data() + size_t(e) * eb, ff_exp, n_embd);
            m::pack_q8_0_to_q8_0_p_cpu(raw_d.data(), down_h.data() + size_t(e) * deb, n_embd, ff_exp);
        }
        gate_d = std::make_unique<DevMem>(q, size_t(ne) * eb);
        up_d = std::make_unique<DevMem>(q, size_t(ne) * eb);
        down_d = std::make_unique<DevMem>(q, size_t(ne) * deb);
        q.memcpy(gate_d->ptr, gate_h.data(), size_t(ne) * eb).wait_and_throw();
        q.memcpy(up_d->ptr, up_h.data(), size_t(ne) * eb).wait_and_throw();
        q.memcpy(down_d->ptr, down_h.data(), size_t(ne) * deb).wait_and_throw();
        if (!keep_host) {
            gate_h.clear();
            gate_h.shrink_to_fit();
            up_h.clear();
            up_h.shrink_to_fit();
            down_h.clear();
            down_h.shrink_to_fit();
        }
    }
};

struct MoeWork {
    std::unique_ptr<DevMem> x, ids, wts, act, out, scratch;
    MoeWork(sycl::queue& q, int max_m, int top_k, int n_experts, int ff_exp, int n_embd, bool exact_only)
        : x(std::make_unique<DevMem>(q, size_t(max_m) * size_t(n_embd) * sizeof(float))),
          ids(std::make_unique<DevMem>(q, size_t(max_m) * size_t(top_k) * sizeof(int32_t))),
          wts(std::make_unique<DevMem>(q, size_t(max_m) * size_t(top_k) * sizeof(float))),
          act(std::make_unique<DevMem>(q, size_t(max_m) * size_t(top_k) * size_t(ff_exp) * sizeof(float))),
          out(std::make_unique<DevMem>(q, size_t(max_m) * size_t(n_embd) * sizeof(float))),
          scratch(std::make_unique<DevMem>(q, m::q8p_moe_scratch_bytes(max_m, top_k, n_experts, ff_exp, n_embd, exact_only) + 256)) {
    }
};

bool launch_and_wait(sycl::queue& q, const Bank& b, MoeWork& w, int M, int top_k, int n_experts, int ff_exp, int n_embd,
                     bool exact_only) {
    const size_t sb = m::q8p_moe_scratch_bytes(M, top_k, n_experts, ff_exp, n_embd, exact_only);
    const bool ok = m::try_launch_moe_q8p(q, b.gate_d->as<uint8_t>(), b.up_d->as<uint8_t>(), b.down_d->as<uint8_t>(),
                                          w.x->as<float>(), w.ids->as<int32_t>(), w.wts->as<float>(),
                                          w.act->as<float>(), w.out->as<float>(), M, top_k, ff_exp, n_embd, n_experts,
                                          exact_only, w.scratch->ptr, sb);
    if (ok) q.wait_and_throw();
    return ok;
}

std::vector<float> gpu_m1_rows(sycl::queue& q, const Bank& b, const float* hx, const int32_t* hids, const float* hwts,
                               int M, int top_k, int n_experts, int ff_exp, int n_embd) {
    MoeWork w(q, M, top_k, n_experts, ff_exp, n_embd, true);
    std::vector<float> out(size_t(M) * size_t(n_embd));
    q.memcpy(w.x->ptr, hx, size_t(M) * size_t(n_embd) * sizeof(float)).wait_and_throw();
    q.memcpy(w.ids->ptr, hids, size_t(M) * size_t(top_k) * sizeof(int32_t)).wait_and_throw();
    q.memcpy(w.wts->ptr, hwts, size_t(M) * size_t(top_k) * sizeof(float)).wait_and_throw();
    for (int mi = 0; mi < M; ++mi) {
        const size_t soff = size_t(mi) * size_t(n_embd);
        const size_t koff = size_t(mi) * size_t(top_k);
        const bool ok = m::try_launch_moe_q8p(
            q, b.gate_d->as<uint8_t>(), b.up_d->as<uint8_t>(), b.down_d->as<uint8_t>(),
            w.x->as<float>() + soff, w.ids->as<int32_t>() + koff, w.wts->as<float>() + koff, w.act->as<float>(),
            w.out->as<float>(), 1, top_k, ff_exp, n_embd, n_experts, true, nullptr, 0);
        check(ok, "M=1 per-row launch returned true (scratch=nullptr allowed for M=1)");
        q.wait_and_throw();
        q.memcpy(out.data() + soff, w.out->ptr, size_t(n_embd) * sizeof(float)).wait_and_throw();
    }
    return out;
}

void fill_x_vec(std::vector<float>& hx, int M, int n_embd, uint64_t seed) {
    hx.resize(size_t(M) * size_t(n_embd));
    Rng rng(seed);
    for (float& f : hx) {
        const uint64_t r = rng.next_u64() & 63u;
        f = (r == 0) ? -0.0f : (r == 1) ? 0.0f : rng.next_float_sym(2.0f);
    }
}

void fill_w_vec(std::vector<float>& hw, int M, int top_k, uint64_t seed) {
    hw.resize(size_t(M) * size_t(top_k));
    Rng rng(seed);
    for (float& f : hw) f = rng.next_float_sym(1.0f) + 0.6f;  // mostly positive router-like weights
}

void fill_ids_valid(std::vector<int32_t>& hids, int M, int top_k, int n_experts, uint64_t seed) {
    hids.resize(size_t(M) * size_t(top_k));
    Rng rng(seed);
    for (int32_t& v : hids) v = static_cast<int32_t>(rng.next_u64() % uint64_t(n_experts));
}

double median_ms_vec(std::vector<double> ms) {
    std::sort(ms.begin(), ms.end());
    if (ms.empty()) return 0.0;
    const size_t n = ms.size();
    return (n & 1) ? ms[n / 2] : 0.5 * (ms[n / 2 - 1] + ms[n / 2]);
}

}  // namespace

int main() {
    try {
        const auto devs = sycl::device::get_devices(sycl::info::device_type::gpu);
        if (devs.empty()) {
            std::cerr << "No GPU device found\n";
            ++g_failures;
            ++g_skipped;
            return 1;
        }
        const sycl::device dev = devs.front();
        sycl::context ctx{dev};
        sycl::queue q{ctx, dev, sycl::property::queue::in_order{}};
        std::cout << std::setprecision(9);
        std::cout << "Device: " << dev.get_info<sycl::info::device::name>() << "\n";

        // =============================================================================================================
        // 1. Q8_0 -> Q8_0_P repack: public bank helper + direct Lfm3RepackQ80PKernel
        // =============================================================================================================
        {
            // 1a. n_experts=4, N=1536, K=2048 via repack_q8_0_expert_bank_inplace
            {
                const int ne = 4, N = 1536, K = 2048;
                const size_t eb = m::q8p_expert_bytes(N, K), nb_raw = q80_bytes(N, K);
                check(eb == nb_raw, "Q8_0_P expert bytes equal Q8_0 bytes");
                Rng rng(0xC0FFEE1234ull);
                std::vector<uint8_t> raw(size_t(ne) * nb_raw), expected(size_t(ne) * eb);
                for (size_t i = 0; i < raw.size(); ++i) raw[i] = rng.next_u8();  // fully random incl. all FP16 bit patterns
                for (int e = 0; e < ne; ++e)
                    check(m::pack_q8_0_to_q8_0_p_cpu(raw.data() + size_t(e) * nb_raw, expected.data() + size_t(e) * eb, N, K),
                          "CPU pack returned true for expert");

                DevMem d_bank(q, raw.size());
                q.memcpy(d_bank.ptr, raw.data(), raw.size()).wait_and_throw();
                uint32_t wtype = b70::GGML_Q8_0;
                uint8_t* tmp = nullptr;
                size_t tmp_cap = 0, vram_total = 0;
                const bool ok = m::repack_q8_0_expert_bank_inplace(q, ctx, d_bank.as<uint8_t>(), wtype, ne, N, K, tmp, tmp_cap,
                                                                   eb, vram_total);
                std::vector<uint8_t> got(raw.size());
                q.memcpy(got.data(), d_bank.ptr, got.size()).wait_and_throw();
                const size_t bd = byte_diffs(got.data(), expected.data(), expected.size());

                std::vector<uint8_t> back(raw.size(), 0);
                bool unpack_ok = true;
                for (int e = 0; e < ne; ++e)
                    unpack_ok = m::unpack_q8_0_p_to_q8_0_cpu(got.data() + size_t(e) * eb, back.data() + size_t(e) * nb_raw, N, K) &&
                                unpack_ok;
                const size_t rt = byte_diffs(back.data(), raw.data(), raw.size());
                std::cout << "[repack bank] n_experts=4 N=1536 K=2048 byte_diff=" << bd << " roundtrip_diff=" << rt
                          << " wtype=" << wtype << "\n";
                check(ok && wtype == b70::GGML_Q8_0_P && tmp != nullptr && tmp_cap >= eb && bd == 0 && unpack_ok && rt == 0,
                      "repack bank (4,1536,2048) bitwise byte_diff=0, wtype updated, unpack round-trip exact");
                if (tmp) sycl::free(tmp, ctx);

                // Negative repack: already Q8_0_P wtype or out-of-order queue returns false and leaves bank untouched.
                DevMem d_bank2(q, raw.size());
                q.memcpy(d_bank2.ptr, raw.data(), raw.size()).wait_and_throw();
                uint32_t wt_planar = b70::GGML_Q8_0_P;
                uint8_t* tmp2 = nullptr;
                size_t tmp_cap2 = 0, vram_total2 = 0;
                const bool rej_wt = m::repack_q8_0_expert_bank_inplace(q, ctx, d_bank2.as<uint8_t>(), wt_planar, ne, N, K, tmp2,
                                                                       tmp_cap2, 0, vram_total2);
                sycl::queue ooq{ctx, dev};
                uint32_t wt_q8 = b70::GGML_Q8_0;
                bool rej_ooq = true;
                if (!ooq.is_in_order()) {
                    rej_ooq = !m::repack_q8_0_expert_bank_inplace(ooq, ctx, d_bank2.as<uint8_t>(), wt_q8, ne, N, K, tmp2, tmp_cap2, 0,
                                                                 vram_total2);
                    ooq.wait_and_throw();
                }
                std::vector<uint8_t> got2(raw.size());
                q.memcpy(got2.data(), d_bank2.ptr, got2.size()).wait_and_throw();
                check(!rej_wt && wt_planar == b70::GGML_Q8_0_P && rej_ooq && wt_q8 == b70::GGML_Q8_0 && tmp2 == nullptr &&
                          byte_diffs(got2.data(), raw.data(), raw.size()) == 0,
                      "repack guards reject non-Q8_0 wtype / out-of-order queue cleanly without touching bytes");
            }

            // 1b. Ragged N=17, K=64 via bank helper AND direct Lfm3RepackQ80PKernel on one matrix
            {
                const int ne = 4, N = 17, K = 64;
                const size_t eb = m::q8p_expert_bytes(N, K);
                Rng rng(0x123456789ull);
                std::vector<uint8_t> raw(size_t(ne) * eb), expected(size_t(ne) * eb);
                for (size_t i = 0; i < raw.size(); ++i) raw[i] = rng.next_u8();

                DevMem d_bank(q, raw.size());
                q.memcpy(d_bank.ptr, raw.data(), raw.size()).wait_and_throw();
                uint32_t wtype = b70::GGML_Q8_0;
                uint8_t* tmp = nullptr;
                size_t tmp_cap = 0;
                const bool ok_bank = m::repack_matrices_inplace(q, ctx, d_bank.as<uint8_t>(), wtype, ne, N, K, tmp, tmp_cap, eb, 0);
                std::vector<uint8_t> got(raw.size());
                q.memcpy(got.data(), d_bank.ptr, got.size()).wait_and_throw();
                for (int e = 0; e < ne; ++e)
                    m::pack_q8_0_to_q8_0_p_cpu(raw.data() + size_t(e) * eb, expected.data() + size_t(e) * eb, N, K);
                const size_t bd_bank = byte_diffs(got.data(), expected.data(), expected.size());
                std::vector<uint8_t> back(raw.size());
                bool un_ok = true;
                for (int e = 0; e < ne; ++e)
                    un_ok = m::unpack_q8_0_p_to_q8_0_cpu(got.data() + size_t(e) * eb, back.data() + size_t(e) * eb, N, K) && un_ok;
                const size_t rt_bank = byte_diffs(back.data(), raw.data(), raw.size());
                if (tmp) sycl::free(tmp, ctx);

                // Direct Lfm3RepackQ80PKernel on matrix 0 of the ragged bank.
                DevMem d_one(q, eb), d_one_out(q, eb);
                q.memcpy(d_one.ptr, raw.data(), eb).wait_and_throw();
                m::Lfm3RepackQ80PKernel k{};
                k.src = d_one.as<uint8_t>();
                k.dst = d_one_out.as<uint8_t>();
                k.blocks = size_t(N) * size_t(K / 32);
                k.codes = size_t(N) * size_t(K);
                q.parallel_for(sycl::nd_range<1>((k.blocks + 7) / 8 * 128, 128), k).wait_and_throw();
                std::vector<uint8_t> got_one(eb), expected_one(eb), back_one(eb);
                q.memcpy(got_one.data(), d_one_out.ptr, eb).wait_and_throw();
                m::pack_q8_0_to_q8_0_p_cpu(raw.data(), expected_one.data(), N, K);
                m::unpack_q8_0_p_to_q8_0_cpu(got_one.data(), back_one.data(), N, K);
                const size_t bd_one = byte_diffs(got_one.data(), expected_one.data(), eb);
                const size_t rt_one = byte_diffs(back_one.data(), raw.data(), eb);
                std::cout << "[repack ragged] N=17 K=64 bank_byte_diff=" << bd_bank << " kernel_byte_diff=" << bd_one
                          << " roundtrip_diff=" << (rt_bank + rt_one) << "\n";
                check(ok_bank && wtype == b70::GGML_Q8_0_P && bd_bank == 0 && un_ok && rt_bank == 0 &&
                          bd_one == 0 && rt_one == 0,
                      "repack ragged N=17 K=64 (helper + direct Lfm3RepackQ80PKernel) byte_diff=0 and round-trip exact");
            }
        }

        // =============================================================================================================
        // 2. EmbedLookupQ80PKernel via launch_embed_lookup_q8p: bitwise 0-ULP + canonical +0.0f on OOB
        // =============================================================================================================
        {
            const int vocab = 259, K = 256, nb = K / 32;
            std::vector<uint8_t> raw(q80_bytes(vocab, K)), planar(q80_bytes(vocab, K));
            Rng rng(0xE3BED123ull);
            for (int t = 0; t < vocab; ++t) {
                for (int b = 0; b < nb; ++b) {
                    uint8_t* blk = raw.data() + (size_t(t) * nb + size_t(b)) * m::kBlockBytes;
                    uint16_t sc = random_finite_scale(rng, false);
                    if (t == 0) sc = 0x8000u;  // -0.0f scale
                    if (t == 1) sc = (b == 0) ? 0x0001u : (b == 1) ? 0x8001u : (b == 2) ? 0x03FFu : 0x0003u;  // subnormals
                    if (t == 2 || t == 3) sc = 0x3C00u;  // 1.0f scale with -128 / +127 codes
                    if (t == 4) sc = (b & 1) ? 0x3C00u : 0x8000u;
                    blk[0] = static_cast<uint8_t>(sc & 0xFFu);
                    blk[1] = static_cast<uint8_t>(sc >> 8);
                    for (int i = 0; i < 32; ++i) {
                        uint8_t c = rng.next_u8();
                        if (t == 2) c = 0x80u;  // -128
                        if (t == 3) c = 0x7Fu;  // +127
                        if (t == 4) c = ((b * 32 + i) & 1) ? 0x7Fu : 0x80u;
                        if (t == 0 && i == 0) c = 0x01u;  // scale=-0.0, code=+1 -> -0.0f
                        blk[2 + i] = c;
                    }
                }
            }
            check(m::pack_q8_0_to_q8_0_p_cpu(raw.data(), planar.data(), vocab, K), "embed CPU pack ok");
            DevMem dw(q, planar.size());
            q.memcpy(dw.ptr, planar.data(), planar.size()).wait_and_throw();

            auto oracle_embed = [&](const int32_t* toks, int M) {
                std::vector<float> ref(size_t(M) * size_t(K));
                for (int mi = 0; mi < M; ++mi) {
                    const int t = toks[mi];
                    for (int k = 0; k < K; ++k) {
                        float y = 0.0f;
                        if (t >= 0 && t < vocab) {
                            const size_t coff = m::q8p_code_offset(K, size_t(t), 0) + size_t(k);
                            const size_t soff = m::q8p_scale_offset(vocab, K, size_t(t), size_t(k / 32));
                            uint16_t sb = 0;
                            std::memcpy(&sb, planar.data() + soff, 2);
                            const int qv = static_cast<int>(static_cast<int8_t>(planar[coff]));
                            y = static_cast<float>(qv) * half_bits_to_float(sb);  // raw -0.0f preserved, no +0.0f
                        }
                        ref[size_t(mi) * size_t(K) + size_t(k)] = y;
                    }
                }
                return ref;
            };

            auto check_oob_zero = [&](const std::vector<float>& out, const int32_t* toks, int M, const char* tag) {
                bool oob_ok = true;
                for (int mi = 0; mi < M; ++mi) {
                    const int t = toks[mi];
                    if (t >= 0 && t < vocab) continue;
                    for (int k = 0; k < K; ++k)
                        if (std::bit_cast<uint32_t>(out[size_t(mi) * size_t(K) + size_t(k)]) != 0u) oob_ok = false;
                }
                check(oob_ok, std::string("embed OOB tokens write canonical +0.0f (0x00000000): ") + tag);
            };

            auto check_raw_neg_zero = [&](const std::vector<float>& out, const int32_t* toks, int M, const char* tag) {
                // Token 0 has scale=-0.0f in every block and code=+1 at element 0 of each block.
                bool neg_ok = true;
                int n_checked = 0;
                for (int mi = 0; mi < M; ++mi) {
                    if (toks[mi] != 0) continue;
                    for (int b = 0; b < nb; ++b) {
                        const size_t at = size_t(mi) * size_t(K) + size_t(b * 32);
                        ++n_checked;
                        if (std::bit_cast<uint32_t>(out[at]) != 0x80000000u) neg_ok = false;
                    }
                }
                check(neg_ok && n_checked > 0,
                      std::string("embed scale=-0.0 code=+1 preserves raw -0.0f (0x80000000): ") + tag);
            };
            // Oracle contract: swiglu(gate=0, up=-1) = (0 / 2) * -1 = -0.0f without +0.0f canonicalization.
            check(std::bit_cast<uint32_t>(swiglu_cpu(0.0f, -1.0f)) == 0x80000000u,
                  "swiglu(gate=0, up=-1) oracle preserves raw -0.0f (0x80000000)");

            // 2a. Device d_tokens with M=24 covering valid extremes, special rows, -1, vocab, INT32_MAX, INT32_MIN
            {
                const int M = 24;
                std::vector<int32_t> toks = {0, 1, 2, 3, 4, 5, 6, vocab - 1, -1, vocab, std::numeric_limits<int32_t>::max(),
                                             std::numeric_limits<int32_t>::min(), 100, 128, 200, 258};
                while (static_cast<int>(toks.size()) < M) toks.push_back(static_cast<int32_t>(rng.next_u64() % uint64_t(vocab)));
                DevMem dt(q, size_t(M) * sizeof(int32_t)), dout(q, size_t(M) * size_t(K) * sizeof(float));
                q.memcpy(dt.ptr, toks.data(), size_t(M) * sizeof(int32_t)).wait_and_throw();
                m::launch_embed_lookup_q8p(q, dw.as<uint8_t>(), dt.as<int32_t>(), dout.as<float>(), M, vocab, K).wait_and_throw();
                std::vector<float> out(size_t(M) * size_t(K));
                q.memcpy(out.data(), dout.ptr, out.size() * sizeof(float)).wait_and_throw();
                const auto ref = oracle_embed(toks.data(), M);
                const CmpStats cs = compare_f32(out.data(), ref.data(), out.size());
                std::cout << "[embed d_tokens] M=24 vocab=259 K=256 word_mismatches=" << cs.word_mismatches
                          << " nonfinite=" << cs.nonfinite << "\n";
                check(cs.word_mismatches == 0 && std::memcmp(out.data(), ref.data(), out.size() * sizeof(float)) == 0,
                      "embed d_tokens bitwise 0-ULP memcmp parity");
                check_oob_zero(out, toks.data(), M, "d_tokens M=24");
                check_raw_neg_zero(out, toks.data(), M, "d_tokens M=24");
            }

            // 2b. InlineIds8 (d_tokens == nullptr) for M=8, M=5 (partial), M=1
            for (int M : {8, 5, 1}) {
                m::InlineIds8 few{};
                const int32_t pool_ids[8] = {0, 1, 2, -1, vocab, std::numeric_limits<int32_t>::max(), 4, vocab - 1};
                for (int i = 0; i < 8; ++i) few.ids[i] = pool_ids[i];
                DevMem dout(q, size_t(M) * size_t(K) * sizeof(float));
                m::launch_embed_lookup_q8p(q, dw.as<uint8_t>(), nullptr, dout.as<float>(), M, vocab, K, few).wait_and_throw();
                std::vector<float> out(size_t(M) * size_t(K));
                q.memcpy(out.data(), dout.ptr, out.size() * sizeof(float)).wait_and_throw();
                const auto ref = oracle_embed(few.ids, M);
                const CmpStats cs = compare_f32(out.data(), ref.data(), out.size());
                std::cout << "[embed InlineIds8] M=" << M << " word_mismatches=" << cs.word_mismatches << "\n";
                check(cs.word_mismatches == 0 && std::memcmp(out.data(), ref.data(), out.size() * sizeof(float)) == 0,
                      "embed InlineIds8 bitwise 0-ULP memcmp parity");
                check_oob_zero(out, few.ids, M, "InlineIds8");
                check_raw_neg_zero(out, few.ids, M, "InlineIds8");
            }

            // 2c. Embed argument guards (throw std::invalid_argument cleanly, no fault)
            {
                int caught = 0;
                auto expect_throw = [&](auto fn) {
                    try {
                        fn();
                    } catch (const std::invalid_argument&) {
                        ++caught;
                    }
                };
                DevMem dout(q, size_t(10) * size_t(K) * sizeof(float));
                expect_throw([&]() { m::launch_embed_lookup_q8p(q, dw.as<uint8_t>(), nullptr, dout.as<float>(), 9, vocab, K); });
                expect_throw([&]() { m::launch_embed_lookup_q8p(q, dw.as<uint8_t>(), nullptr, dout.as<float>(), 0, vocab, K); });
                expect_throw([&]() { m::launch_embed_lookup_q8p(q, dw.as<uint8_t>(), nullptr, dout.as<float>(), -1, vocab, K); });
                expect_throw([&]() { m::launch_embed_lookup_q8p(q, nullptr, nullptr, dout.as<float>(), 4, vocab, K); });
                expect_throw([&]() { m::launch_embed_lookup_q8p(q, dw.as<uint8_t>(), nullptr, nullptr, 4, vocab, K); });
                expect_throw([&]() { m::launch_embed_lookup_q8p(q, dw.as<uint8_t>(), nullptr, dout.as<float>(), 4, vocab, 32); });
                expect_throw([&]() { m::launch_embed_lookup_q8p(q, dw.as<uint8_t>(), nullptr, dout.as<float>(), 4, 0, K); });
                check(caught == 7, "launch_embed_lookup_q8p invalid args throw std::invalid_argument");
            }
        }

        // =============================================================================================================
        // 3. M = 1 exact FP32 MoE (exact_only=true)
        // =============================================================================================================
        {
            // 3a. LFM2.5-24B-A2B shape: ff_exp=1536, n_embd=2048, top_k=4, n_experts=8
            {
                const int ne = 8, ff = 1536, K = 2048, tk = 4;
                Bank bank(q, ne, ff, K, 0x11F2A5ull, true, true, true);  // includes -0.0f and subnormal scales
                const int Ms[] = {1, 3, 5};
                for (int M : Ms) {
                    MoeWork w(q, M, tk, ne, ff, K, true);
                    std::vector<float> hx, hw;
                    std::vector<int32_t> hids;
                    fill_x_vec(hx, M, K, 0xA100ull + uint64_t(M));
                    fill_w_vec(hw, M, tk, 0xB200ull + uint64_t(M));
                    fill_ids_valid(hids, M, tk, ne, 0xC300ull + uint64_t(M));
                    q.memcpy(w.x->ptr, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
                    q.memcpy(w.ids->ptr, hids.data(), hids.size() * sizeof(int32_t)).wait_and_throw();
                    q.memcpy(w.wts->ptr, hw.data(), hw.size() * sizeof(float)).wait_and_throw();
                    const bool ok = launch_and_wait(q, bank, w, M, tk, ne, ff, K, true);
                    std::vector<float> out(size_t(M) * size_t(K)), ref(size_t(M) * size_t(K));
                    q.memcpy(out.data(), w.out->ptr, out.size() * sizeof(float)).wait_and_throw();
                    cpu_moe_exact(bank.gate_h.data(), bank.up_h.data(), bank.down_h.data(), ne, ff, K, tk, M, hx.data(),
                                  hids.data(), hw.data(), ref.data());
                    const CmpStats cs = compare_f32(out.data(), ref.data(), out.size());
                    std::cout << "[moe exact] M=" << M << " ff=1536 E=2048 tk=4 ne=8 word_mismatches=" << cs.word_mismatches
                              << " max_ulp=" << cs.max_ulp << " relL2=" << cs.relL2 << " max_abs=" << cs.max_abs << "\n";
                    check(ok && exact_oracle_pass(cs), "M=1/small-M exact matches scalar FP32 oracle (0-ULP or exp2 ULP tol)");
                }

                // Invalid negative/OOB expert IDs, duplicates, and all-invalid -> +0.0f
                {
                    const int M = 1;
                    MoeWork w(q, M, tk, ne, ff, K, true);
                    std::vector<float> hx, hw, out(static_cast<size_t>(K));
                    fill_x_vec(hx, M, K, 0xD400ull);
                    fill_w_vec(hw, M, tk, 0xE500ull);
                    std::vector<int32_t> hids = {-1, 0, ne, std::numeric_limits<int32_t>::max()};
                    q.memcpy(w.x->ptr, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
                    q.memcpy(w.ids->ptr, hids.data(), hids.size() * sizeof(int32_t)).wait_and_throw();
                    q.memcpy(w.wts->ptr, hw.data(), hw.size() * sizeof(float)).wait_and_throw();
                    const bool ok = launch_and_wait(q, bank, w, M, tk, ne, ff, K, true);
                    q.memcpy(out.data(), w.out->ptr, out.size() * sizeof(float)).wait_and_throw();
                    std::vector<float> ref(static_cast<size_t>(K));
                    cpu_moe_exact(bank.gate_h.data(), bank.up_h.data(), bank.down_h.data(), ne, ff, K, tk, M, hx.data(),
                                  hids.data(), hw.data(), ref.data());
                    const CmpStats cs = compare_f32(out.data(), ref.data(), out.size());
                    check(ok && exact_oracle_pass(cs), "M=1 mixed invalid (-1, n_experts, INT32_MAX) expert IDs match oracle");

                    std::vector<int32_t> all_bad = {-1, ne, std::numeric_limits<int32_t>::min(),
                                                   std::numeric_limits<int32_t>::max()};
                    q.memcpy(w.ids->ptr, all_bad.data(), all_bad.size() * sizeof(int32_t)).wait_and_throw();
                    check(launch_and_wait(q, bank, w, M, tk, ne, ff, K, true), "M=1 all-invalid launch ok");
                    q.memcpy(out.data(), w.out->ptr, out.size() * sizeof(float)).wait_and_throw();
                    bool all_pos_zero = true;
                    for (float f : out)
                        if (std::bit_cast<uint32_t>(f) != 0u) all_pos_zero = false;
                    check(all_pos_zero, "M=1 all-invalid expert IDs write canonical +0.0f");
                }
            }

            // 3b. Small edge shape n_experts=4, ff_exp=64, n_embd=64: duplicates, top_k=16 > n_experts, -0.0f/subnormal scales
            {
                const int ne = 4, ff = 64, K = 64;
                Bank bank(q, ne, ff, K, 0x55AA77ull, true, true, true);
                for (int tk : {4, 16}) {
                    const int M = 1;
                    MoeWork w(q, M, tk, ne, ff, K, true);
                    std::vector<float> hx, hw, out(static_cast<size_t>(K)), ref(static_cast<size_t>(K));
                    fill_x_vec(hx, M, K, 0xFEEDull + uint64_t(tk));
                    fill_w_vec(hw, M, tk, 0xBEEFull + uint64_t(tk));
                    std::vector<int32_t> hids(static_cast<size_t>(tk));
                    for (int s = 0; s < tk; ++s) hids[size_t(s)] = (s % 4 == 3) ? 0 : static_cast<int32_t>(s % ne);  // heavy dups
                    if (tk == 16) {
                        hids[3] = -1;
                        hids[7] = ne;
                        hids[11] = std::numeric_limits<int32_t>::max();
                    }
                    q.memcpy(w.x->ptr, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
                    q.memcpy(w.ids->ptr, hids.data(), hids.size() * sizeof(int32_t)).wait_and_throw();
                    q.memcpy(w.wts->ptr, hw.data(), hw.size() * sizeof(float)).wait_and_throw();
                    const bool ok = launch_and_wait(q, bank, w, M, tk, ne, ff, K, true);
                    q.memcpy(out.data(), w.out->ptr, out.size() * sizeof(float)).wait_and_throw();
                    cpu_moe_exact(bank.gate_h.data(), bank.up_h.data(), bank.down_h.data(), ne, ff, K, tk, M, hx.data(),
                                  hids.data(), hw.data(), ref.data());
                    const CmpStats cs = compare_f32(out.data(), ref.data(), out.size());
                    std::cout << "[moe exact small] M=1 ff=64 E=64 tk=" << tk << " word_mismatches=" << cs.word_mismatches
                              << " max_ulp=" << cs.max_ulp << "\n";
                    check(ok && exact_oracle_pass(cs), "small edge exact (duplicates / invalid IDs / top_k=16 / subnormals)");
                }
            }
        }

        // =============================================================================================================
        // 4. M >= 2 exact FP32 MoE (exact_only=true, M=2, 7, 16): vs scalar oracle AND vs M=1 per row (0-ULP memcmp)
        // =============================================================================================================
        {
            const int ne = 8, ff = 1536, K = 2048, tk = 4;
            Bank bank(q, ne, ff, K, 0x22B3C4ull, true, true, true);
            for (int M : {2, 7, 16}) {
                MoeWork w(q, M, tk, ne, ff, K, true);
                std::vector<float> hx, hw, out(size_t(M) * size_t(K)), ref(size_t(M) * size_t(K));
                std::vector<int32_t> hids;
                fill_x_vec(hx, M, K, 0x1000ull + uint64_t(M));
                fill_w_vec(hw, M, tk, 0x2000ull + uint64_t(M));
                fill_ids_valid(hids, M, tk, ne, 0x3000ull + uint64_t(M));
                if (M == 7) {  // inject duplicates and OOB into one mixed row set too
                    hids[4] = hids[0];
                    hids[9] = -1;
                    hids[15] = ne + 3;
                }
                q.memcpy(w.x->ptr, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
                q.memcpy(w.ids->ptr, hids.data(), hids.size() * sizeof(int32_t)).wait_and_throw();
                q.memcpy(w.wts->ptr, hw.data(), hw.size() * sizeof(float)).wait_and_throw();
                const bool ok = launch_and_wait(q, bank, w, M, tk, ne, ff, K, true);
                q.memcpy(out.data(), w.out->ptr, out.size() * sizeof(float)).wait_and_throw();
                cpu_moe_exact(bank.gate_h.data(), bank.up_h.data(), bank.down_h.data(), ne, ff, K, tk, M, hx.data(),
                              hids.data(), hw.data(), ref.data());
                const CmpStats cs_cpu = compare_f32(out.data(), ref.data(), out.size());
                const auto out_m1 = gpu_m1_rows(q, bank, hx.data(), hids.data(), hw.data(), M, tk, ne, ff, K);
                size_t row_word_diffs = 0;
                for (size_t i = 0; i < out.size(); ++i)
                    if (std::bit_cast<uint32_t>(out[i]) != std::bit_cast<uint32_t>(out_m1[i])) ++row_word_diffs;
                std::cout << "[moe exact M>=2] M=" << M << " cpu_word_mismatches=" << cs_cpu.word_mismatches
                          << " cpu_max_ulp=" << cs_cpu.max_ulp << " vs_M1_word_diffs=" << row_word_diffs
                          << " relL2=" << cs_cpu.relL2 << "\n";
                check(ok && exact_oracle_pass(cs_cpu), "M>=2 exact matches scalar FP32 oracle");
                check(row_word_diffs == 0, "M>=2 exact bits identical to M=1 per row (0-ULP memcmp)");
            }

            // Small multi-chunk exact (M=257 with top_k=4 -> chunks of 256; M=65 with top_k=16 -> chunks of 64)
            {
                const int ne = 4, ff = 64, K = 64;
                Bank sbank(q, ne, ff, K, 0x99EE11ull, true, true, true);
                for (auto cfg : {std::make_pair(257, 4), std::make_pair(65, 16)}) {
                    const int M = cfg.first, tk2 = cfg.second;
                    MoeWork w(q, M, tk2, ne, ff, K, true);
                    std::vector<float> hx, hw, out(size_t(M) * size_t(K)), ref(size_t(M) * size_t(K));
                    std::vector<int32_t> hids;
                    fill_x_vec(hx, M, K, 0x4000ull + uint64_t(M));
                    fill_w_vec(hw, M, tk2, 0x5000ull + uint64_t(M));
                    fill_ids_valid(hids, M, tk2, ne, 0x6000ull + uint64_t(M));
                    for (size_t i = 13; i < hids.size(); i += 37) hids[i] = -1 - static_cast<int32_t>(i % 3);
                    q.memcpy(w.x->ptr, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
                    q.memcpy(w.ids->ptr, hids.data(), hids.size() * sizeof(int32_t)).wait_and_throw();
                    q.memcpy(w.wts->ptr, hw.data(), hw.size() * sizeof(float)).wait_and_throw();
                    const bool ok = launch_and_wait(q, sbank, w, M, tk2, ne, ff, K, true);
                    q.memcpy(out.data(), w.out->ptr, out.size() * sizeof(float)).wait_and_throw();
                    cpu_moe_exact(sbank.gate_h.data(), sbank.up_h.data(), sbank.down_h.data(), ne, ff, K, tk2, M, hx.data(),
                                  hids.data(), hw.data(), ref.data());
                    const CmpStats cs = compare_f32(out.data(), ref.data(), out.size());
                    std::cout << "[moe exact chunk] M=" << M << " tk=" << tk2 << " word_mismatches=" << cs.word_mismatches
                              << " max_ulp=" << cs.max_ulp << "\n";
                    check(ok && exact_oracle_pass(cs), "multi-chunk exact MoE matches scalar oracle");
                }
            }
        }

        // =============================================================================================================
        // 5. M >= 8 INT8 DPAS MoE (exact_only=false) vs scalar FP32 oracle: relL2 <= 4e-4, zero NaN/Inf
        //    Reuse the n_experts=64 big bank below for Section 7 perf as well.
        // =============================================================================================================
        Bank perf_bank(q, 64, 1536, 2048, 0x64B70FFull, true, false, true);
        {
            for (int M : {8, 16, 256}) {
                const int ne = 64, ff = 1536, K = 2048, tk = 4;
                MoeWork w(q, M, tk, ne, ff, K, false);
                std::vector<float> hx, hw, out(size_t(M) * size_t(K)), ref(size_t(M) * size_t(K));
                std::vector<int32_t> hids;
                fill_x_vec(hx, M, K, 0x7000ull + uint64_t(M));
                fill_w_vec(hw, M, tk, 0x8000ull + uint64_t(M));
                if (M == 256) {
                    for (int i = 0; i < M * tk; ++i) hids.push_back(static_cast<int32_t>(i % ne));  // all 64 active
                } else {
                    fill_ids_valid(hids, M, tk, ne, 0x9000ull + uint64_t(M));
                }
                q.memcpy(w.x->ptr, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
                q.memcpy(w.ids->ptr, hids.data(), hids.size() * sizeof(int32_t)).wait_and_throw();
                q.memcpy(w.wts->ptr, hw.data(), hw.size() * sizeof(float)).wait_and_throw();

                // Also run exact on the same input to report DPAS vs exact-kernel agreement.
                MoeWork we(q, M, tk, ne, ff, K, true);
                q.memcpy(we.x->ptr, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
                q.memcpy(we.ids->ptr, hids.data(), hids.size() * sizeof(int32_t)).wait_and_throw();
                q.memcpy(we.wts->ptr, hw.data(), hw.size() * sizeof(float)).wait_and_throw();
                const bool ok_ex = launch_and_wait(q, perf_bank, we, M, tk, ne, ff, K, true);
                std::vector<float> out_ex(size_t(M) * size_t(K));
                q.memcpy(out_ex.data(), we.out->ptr, out_ex.size() * sizeof(float)).wait_and_throw();
                (void)ok_ex;

                const bool ok = launch_and_wait(q, perf_bank, w, M, tk, ne, ff, K, false);
                q.memcpy(out.data(), w.out->ptr, out.size() * sizeof(float)).wait_and_throw();
                cpu_moe_exact(perf_bank.gate_h.data(), perf_bank.up_h.data(), perf_bank.down_h.data(), ne, ff, K, tk, M,
                              hx.data(), hids.data(), hw.data(), ref.data());
                const CmpStats cs = compare_f32(out.data(), ref.data(), out.size());
                const CmpStats cs_ex = compare_f32(out.data(), out_ex.data(), out.size());
                std::cout << "[moe DPAS] M=" << M << " ne=64 ff=1536 E=2048 relL2=" << cs.relL2 << " max_abs=" << cs.max_abs
                          << " nonfinite=" << cs.nonfinite << " relL2_vs_exact_gpu=" << cs_ex.relL2 << "\n";
                check(ok && cs.nonfinite == 0 && cs.relL2 <= 4e-4, "DPAS relL2 <= 4e-4 vs scalar FP32 oracle and no NaN/Inf");
            }

            // DPAS with invalid expert IDs + all-invalid (+0.0f), and exact fallback on non-DPAS shape.
            {
                const int M = 8, ne = 64, ff = 1536, K = 2048, tk = 4;
                MoeWork w(q, M, tk, ne, ff, K, false);
                std::vector<float> hx, hw, out(size_t(M) * size_t(K)), ref(size_t(M) * size_t(K));
                std::vector<int32_t> hids(size_t(M * tk));
                fill_x_vec(hx, M, K, 0xA10ull);
                fill_w_vec(hw, M, tk, 0xA20ull);
                for (int i = 0; i < M * tk; ++i) {
                    const uint64_t r = i % 8;
                    hids[size_t(i)] = (r == 0) ? -1 : (r == 1) ? ne : (r == 2) ? std::numeric_limits<int32_t>::max()
                                                                          : static_cast<int32_t>((i * 7) % ne);
                }
                q.memcpy(w.x->ptr, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
                q.memcpy(w.ids->ptr, hids.data(), hids.size() * sizeof(int32_t)).wait_and_throw();
                q.memcpy(w.wts->ptr, hw.data(), hw.size() * sizeof(float)).wait_and_throw();
                const bool ok = launch_and_wait(q, perf_bank, w, M, tk, ne, ff, K, false);
                q.memcpy(out.data(), w.out->ptr, out.size() * sizeof(float)).wait_and_throw();
                cpu_moe_exact(perf_bank.gate_h.data(), perf_bank.up_h.data(), perf_bank.down_h.data(), ne, ff, K, tk, M,
                              hx.data(), hids.data(), hw.data(), ref.data());
                const CmpStats cs = compare_f32(out.data(), ref.data(), out.size());
                std::cout << "[moe DPAS invalid ids] M=8 relL2=" << cs.relL2 << " nonfinite=" << cs.nonfinite << "\n";
                check(ok && cs.nonfinite == 0 && cs.relL2 <= 4e-4, "DPAS skips invalid expert IDs and matches oracle");

                std::fill(hids.begin(), hids.end(), -1);
                q.memcpy(w.ids->ptr, hids.data(), hids.size() * sizeof(int32_t)).wait_and_throw();
                check(launch_and_wait(q, perf_bank, w, M, tk, ne, ff, K, false), "DPAS all-invalid launch ok");
                q.memcpy(out.data(), w.out->ptr, out.size() * sizeof(float)).wait_and_throw();
                bool all_pos_zero = true;
                for (float f : out)
                    if (std::bit_cast<uint32_t>(f) != 0u) all_pos_zero = false;
                check(all_pos_zero, "DPAS all-invalid expert IDs write canonical +0.0f");
            }
            {
                // M=16, ff=256, E=256 -> q8p_moe_dpas_shape false, so exact_only=false runs exact kernels.
                const int ne = 8, ff = 256, K = 256, M = 16, tk = 4;
                Bank sbank(q, ne, ff, K, 0xB1B2B3ull, true, true, true);
                MoeWork w(q, M, tk, ne, ff, K, false), we(q, M, tk, ne, ff, K, true);
                std::vector<float> hx, hw;
                std::vector<int32_t> hids;
                fill_x_vec(hx, M, K, 0xB401ull);
                fill_w_vec(hw, M, tk, 0xB402ull);
                fill_ids_valid(hids, M, tk, ne, 0xB403ull);
                for (auto* ww : {&w, &we}) {
                    q.memcpy(ww->x->ptr, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
                    q.memcpy(ww->ids->ptr, hids.data(), hids.size() * sizeof(int32_t)).wait_and_throw();
                    q.memcpy(ww->wts->ptr, hw.data(), hw.size() * sizeof(float)).wait_and_throw();
                }
                const bool ok_f = launch_and_wait(q, sbank, w, M, tk, ne, ff, K, false);
                const bool ok_e = launch_and_wait(q, sbank, we, M, tk, ne, ff, K, true);
                std::vector<float> of(size_t(M) * size_t(K)), oe(size_t(M) * size_t(K));
                q.memcpy(of.data(), w.out->ptr, of.size() * sizeof(float)).wait_and_throw();
                q.memcpy(oe.data(), we.out->ptr, oe.size() * sizeof(float)).wait_and_throw();
                check(ok_f && ok_e && std::memcmp(of.data(), oe.data(), of.size() * sizeof(float)) == 0,
                      "exact_only=false on non-DPAS shape falls back to bitwise-identical exact kernels");
            }

            // Also verify n_experts=8 DPAS shape explicitly (smaller expert pool, heavy tile reuse).
            {
                const int ne = 8, ff = 1024, K = 1024, M = 8, tk = 4;
                Bank sbank(q, ne, ff, K, 0xC8C8C8ull, true, true, true);
                MoeWork w(q, M, tk, ne, ff, K, false);
                std::vector<float> hx, hw, out(size_t(M) * size_t(K)), ref(size_t(M) * size_t(K));
                std::vector<int32_t> hids;
                fill_x_vec(hx, M, K, 0xC801ull);
                fill_w_vec(hw, M, tk, 0xC802ull);
                fill_ids_valid(hids, M, tk, ne, 0xC803ull);
                q.memcpy(w.x->ptr, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
                q.memcpy(w.ids->ptr, hids.data(), hids.size() * sizeof(int32_t)).wait_and_throw();
                q.memcpy(w.wts->ptr, hw.data(), hw.size() * sizeof(float)).wait_and_throw();
                const bool ok = launch_and_wait(q, sbank, w, M, tk, ne, ff, K, false);
                q.memcpy(out.data(), w.out->ptr, out.size() * sizeof(float)).wait_and_throw();
                cpu_moe_exact(sbank.gate_h.data(), sbank.up_h.data(), sbank.down_h.data(), ne, ff, K, tk, M, hx.data(),
                              hids.data(), hw.data(), ref.data());
                const CmpStats cs = compare_f32(out.data(), ref.data(), out.size());
                std::cout << "[moe DPAS ne=8] M=8 ff=1024 E=1024 relL2=" << cs.relL2 << " max_abs=" << cs.max_abs
                          << " nonfinite=" << cs.nonfinite << "\n";
                check(ok && cs.nonfinite == 0 && cs.relL2 <= 4e-4, "DPAS ne=8 ff=1024 E=1024 relL2 <= 4e-4 vs oracle");
            }

            // Tiles of 16 hits around both edges: up to 8 hits skip the second half, 17 open a second tile.
            {
                // One expert takes `cnt` of 17 tokens and the others have no expert. The sets are nested, so a token has the same bits in
                // every run that has it: neither its place in a tile, nor the padding, nor the second half may show.
                const int ne = 8, ff = 1024, K = 1024, M = 17, tk = 1, expert = 5;
                Bank sbank(q, ne, ff, K, 0xD16D16ull, true, false, true);
                std::vector<float> hx, hw;
                fill_x_vec(hx, M, K, 0xD1601ull);
                fill_w_vec(hw, M, tk, 0xD1602ull);
                const size_t act_floats = size_t(M) * size_t(ff), rec_floats = m::record_bytes(ff) / sizeof(float);
                const uint32_t mark = 0x7FC0BEEFu;   // a NaN: also shows if a kernel reads what none has written
                std::vector<float> full;             // of cnt = 17
                for (int cnt : {17, 16, 15, 9, 8, 7, 1}) {
                    const std::string tag = " cnt=" + std::to_string(cnt);
                    MoeWork w(q, M, tk, ne, ff, K, false);
                    const size_t sb = m::q8p_moe_scratch_bytes(M, tk, ne, ff, K, false);
                    std::vector<int32_t> hids(size_t(M), -1);
                    for (int i = 0; i < cnt; ++i) hids[size_t(i * 5 % M)] = expert;
                    q.memcpy(w.x->ptr, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
                    q.memcpy(w.ids->ptr, hids.data(), hids.size() * sizeof(int32_t)).wait_and_throw();
                    q.memcpy(w.wts->ptr, hw.data(), hw.size() * sizeof(float)).wait_and_throw();
                    q.fill(w.act->as<uint32_t>(), mark, act_floats).wait_and_throw();
                    q.fill(w.scratch->as<uint32_t>(), mark, (sb + 256) / 4).wait_and_throw();
                    const bool ok = launch_and_wait(q, sbank, w, M, tk, ne, ff, K, false);
                    std::vector<float> out(size_t(M) * size_t(K)), ref(out.size());
                    std::vector<uint32_t> act(act_floats), tail(64), plan(16 + 2 * 32);
                    q.memcpy(out.data(), w.out->ptr, out.size() * sizeof(float)).wait_and_throw();
                    q.memcpy(act.data(), w.act->ptr, act.size() * sizeof(uint32_t)).wait_and_throw();
                    q.memcpy(tail.data(), w.scratch->as<uint8_t>() + sb, 256).wait_and_throw();
                    q.memcpy(plan.data(), w.scratch->ptr, plan.size() * sizeof(uint32_t)).wait_and_throw();
                    cpu_moe_exact(sbank.gate_h.data(), sbank.up_h.data(), sbank.down_h.data(), ne, ff, K, tk, M, hx.data(), hids.data(),
                                  hw.data(), ref.data());
                    const CmpStats cs = compare_f32(out.data(), ref.data(), out.size());
                    std::cout << "[moe DPAS tile]" << tag << " relL2=" << cs.relL2 << " max_abs=" << cs.max_abs
                              << " nonfinite=" << cs.nonfinite << "\n";
                    check(ok && cs.nonfinite == 0 && cs.relL2 <= 4e-5, "DPAS single-expert tile relL2 <= 4e-5, no NaN/Inf" + tag);

                    // The plan: the expert's tiles, then one of the tokens without an expert if there are any.
                    const uint32_t want_tiles = uint32_t((cnt + 15) / 16 + (M - cnt + 15) / 16);
                    bool plan_ok = plan[0] == want_tiles && plan[16] == uint32_t(expert) && plan[17] == uint32_t(std::min(cnt, 16));
                    if (cnt == 17) plan_ok = plan_ok && plan[48] == uint32_t(expert) && plan[49] == 1u;
                    if (cnt < 17) plan_ok = plan_ok && plan[48] == 0xFFFFFFFFu && plan[49] == uint32_t(M - cnt);
                    for (int i = 0, m0 = 0; m0 < M; ++m0) {
                        if (hids[size_t(m0)] != expert) continue;
                        const size_t at = size_t(16 + i / 16 * 32 + 2 + i % 16);
                        plan_ok = plan_ok && plan[at] == (uint32_t(m0) << 16 | uint32_t(m0));   // tk = 1: slot == token
                        ++i;
                    }
                    check(plan_ok, "DPAS plan: 128-byte records of up to 16 ascending hits" + tag);

                    if (cnt == 17) full = out;
                    bool same = true, zero = true, unused = true;
                    for (int mi = 0; mi < M; ++mi) {
                        const float* const row = out.data() + size_t(mi) * size_t(K);
                        const bool hit = hids[size_t(mi)] == expert;
                        if (hit) same = same && std::memcmp(row, full.data() + size_t(mi) * size_t(K), size_t(K) * sizeof(float)) == 0;
                        else
                            for (int k = 0; k < K; ++k) zero = zero && std::bit_cast<uint32_t>(row[k]) == 0u;
                        for (size_t k = hit ? rec_floats : 0; k < size_t(ff); ++k) unused = unused && act[size_t(mi) * size_t(ff) + k] == mark;
                    }
                    for (uint32_t v : tail) unused = unused && v == mark;
                    check(same, "DPAS rows have the same bits in tiles of any size" + tag);
                    check(zero, "DPAS rows without an expert are +0.0f" + tag);
                    check(unused, "DPAS writes no activation record of a skipped slot and nothing behind the scratch" + tag);
                }
            }
            {
                // All the sizes in one plan, in the LFM2.5 shape: experts 0 .. 6 take 1, 7, 8, 9, 15, 16 and 17 pairs, expert 7 takes 50
                // and 5 pairs have no expert, spread over 32 tokens.
                const int ne = 8, ff = 1536, K = 2048, M = 32, tk = 4;
                Bank sbank(q, ne, ff, K, 0xD26D26ull, true, false, true);
                MoeWork w(q, M, tk, ne, ff, K, false);
                std::vector<float> hx, hw, out(size_t(M) * size_t(K)), ref(size_t(M) * size_t(K));
                std::vector<int32_t> sorted, hids(size_t(M * tk));
                const int hits[ne] = {1, 7, 8, 9, 15, 16, 17, 50};
                for (int e = 0; e < ne; ++e) sorted.insert(sorted.end(), size_t(hits[e]), e);
                sorted.insert(sorted.end(), hids.size() - sorted.size(), ne);
                for (size_t i = 0; i < hids.size(); ++i) hids[i * 37 % hids.size()] = sorted[i];
                fill_x_vec(hx, M, K, 0xD2601ull);
                fill_w_vec(hw, M, tk, 0xD2602ull);
                q.memcpy(w.x->ptr, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
                q.memcpy(w.ids->ptr, hids.data(), hids.size() * sizeof(int32_t)).wait_and_throw();
                q.memcpy(w.wts->ptr, hw.data(), hw.size() * sizeof(float)).wait_and_throw();
                const bool ok = launch_and_wait(q, sbank, w, M, tk, ne, ff, K, false);
                q.memcpy(out.data(), w.out->ptr, out.size() * sizeof(float)).wait_and_throw();
                cpu_moe_exact(sbank.gate_h.data(), sbank.up_h.data(), sbank.down_h.data(), ne, ff, K, tk, M, hx.data(), hids.data(),
                              hw.data(), ref.data());
                const CmpStats cs = compare_f32(out.data(), ref.data(), out.size());
                std::cout << "[moe DPAS mixed tiles] M=32 ff=1536 E=2048 relL2=" << cs.relL2 << " max_abs=" << cs.max_abs
                          << " nonfinite=" << cs.nonfinite << "\n";
                check(ok && cs.nonfinite == 0 && cs.relL2 <= 4e-5, "DPAS mixed tiles of 1 .. 17 hits relL2 <= 4e-5, no NaN/Inf");
            }
        }

        // =============================================================================================================
        // 6. Negative / guard checks: try_launch_moe_q8p returns false cleanly, throws nothing, submits nothing.
        //    Every buffer is allocated large enough for the claimed shape so even an unexpected true is memory-safe.
        // =============================================================================================================
        {
            Bank sbank(q, 8, 1536, 2048, 0xDEAD123ull, true, false, false);  // keep_host=false to save host RAM
            const int max_m = 16, max_tk = 4, max_ne = 64, max_ff = 1536, max_K = 2048;
            MoeWork w(q, max_m, max_tk, max_ne, max_ff, max_K, false);
            const size_t out_bytes = size_t(max_m) * size_t(max_K) * sizeof(float);
            std::vector<float> sentinel(size_t(max_m) * size_t(max_K), -12345.625f);
            q.memcpy(w.out->ptr, sentinel.data(), out_bytes).wait_and_throw();

            auto returns_false_clean = [&](const char* label, const uint8_t* wg, const uint8_t* wu, const uint8_t* wd,
                                           const float* dx, const int32_t* ids, const float* wts, float* act, float* out,
                                           int M, int tk, int ff, int K, int ne, bool exact_only, void* scratch, size_t sb) {
                bool threw = false, ret = true;
                try {
                    ret = m::try_launch_moe_q8p(q, wg, wu, wd, dx, ids, wts, act, out, M, tk, ff, K, ne, exact_only, scratch, sb);
                    if (ret) q.wait_and_throw();  // only touch out via GPU if a buggy true actually launched
                } catch (...) {
                    threw = true;
                }
                bool untouched = true;
                if (!ret && !threw) {
                    q.wait_and_throw();
                    std::vector<float> got(size_t(max_m) * size_t(max_K));
                    q.memcpy(got.data(), w.out->ptr, out_bytes).wait_and_throw();
                    for (size_t i = 0; i < got.size(); ++i)
                        if (std::bit_cast<uint32_t>(got[i]) != std::bit_cast<uint32_t>(sentinel[i])) untouched = false;
                } else {
                    untouched = false;
                }
                check(!ret && !threw && untouched, std::string("negative guard: ") + label);
            };

            const uint8_t* wg = sbank.gate_d->as<uint8_t>();
            const uint8_t* wu = sbank.up_d->as<uint8_t>();
            const uint8_t* wd = sbank.down_d->as<uint8_t>();
            const float* dx = w.x->as<float>();
            const int32_t* ids = w.ids->as<int32_t>();
            const float* wts = w.wts->as<float>();
            float* act = w.act->as<float>();
            float* out = w.out->as<float>();
            const size_t sb_ex = m::q8p_moe_scratch_bytes(2, 4, 8, 1536, 2048, true);
            const size_t sb_dp = m::q8p_moe_scratch_bytes(8, 4, 8, 1536, 2048, false);

            returns_false_clean("M=0", wg, wu, wd, dx, ids, wts, act, out, 0, 4, 1536, 2048, 8, true, w.scratch->ptr, sb_ex);
            returns_false_clean("M=-3", wg, wu, wd, dx, ids, wts, act, out, -3, 4, 1536, 2048, 8, true, w.scratch->ptr, sb_ex);
            returns_false_clean("unaligned K=32 (K%64!=0)", wg, wu, wd, dx, ids, wts, act, out, 2, 4, 1536, 32, 8, true,
                                w.scratch->ptr, m::q8p_moe_scratch_bytes(2, 4, 8, 1536, 32, true));
            returns_false_clean("unaligned K=100", wg, wu, wd, dx, ids, wts, act, out, 2, 4, 1536, 100, 8, true,
                                w.scratch->ptr, sb_ex);
            returns_false_clean("unaligned ff_exp=32", wg, wu, wd, dx, ids, wts, act, out, 2, 4, 32, 2048, 8, true,
                                w.scratch->ptr, sb_ex);
            returns_false_clean("n_embd > 16384", wg, wu, wd, dx, ids, wts, act, out, 2, 4, 1536, 16512, 8, true,
                                w.scratch->ptr, sb_ex);
            returns_false_clean("top_k=0", wg, wu, wd, dx, ids, wts, act, out, 2, 0, 1536, 2048, 8, true, w.scratch->ptr, sb_ex);
            returns_false_clean("top_k=17 (>16)", wg, wu, wd, dx, ids, wts, act, out, 2, 17, 1536, 2048, 8, true,
                                w.scratch->ptr, sb_ex);
            returns_false_clean("n_experts=0", wg, wu, wd, dx, ids, wts, act, out, 2, 4, 1536, 2048, 0, true, w.scratch->ptr, sb_ex);
            returns_false_clean("n_experts=257 (>256)", wg, wu, wd, dx, ids, wts, act, out, 2, 4, 1536, 2048, 257, true,
                                w.scratch->ptr, sb_ex);
            returns_false_clean("M=2 undersized scratch (need-1)", wg, wu, wd, dx, ids, wts, act, out, 2, 4, 1536, 2048, 8, true,
                                w.scratch->ptr, sb_ex - 1);
            returns_false_clean("M=2 null scratch", wg, wu, wd, dx, ids, wts, act, out, 2, 4, 1536, 2048, 8, true, nullptr, 0);
            returns_false_clean("M=2 misaligned scratch (+1B)", wg, wu, wd, dx, ids, wts, act, out, 2, 4, 1536, 2048, 8, true,
                                reinterpret_cast<void*>(reinterpret_cast<uintptr_t>(w.scratch->ptr) + 1), sb_ex);
            returns_false_clean("DPAS M=8 plan-only scratch too small", wg, wu, wd, dx, ids, wts, act, out, 8, 4, 1536, 2048, 8, false,
                                w.scratch->ptr, sb_ex);
            returns_false_clean("DPAS M=8 scratch need-1", wg, wu, wd, dx, ids, wts, act, out, 8, 4, 1536, 2048, 8, false,
                                w.scratch->ptr, sb_dp - 1);
            returns_false_clean("misaligned w_gate (+4B)", wg + 4, wu, wd, dx, ids, wts, act, out, 2, 4, 1536, 2048, 8, true,
                                w.scratch->ptr, sb_ex);
            returns_false_clean("misaligned w_up (+8B)", wg, wu + 8, wd, dx, ids, wts, act, out, 2, 4, 1536, 2048, 8, true,
                                w.scratch->ptr, sb_ex);
            returns_false_clean("misaligned d_x (+4B)", wg, wu, wd, dx + 1, ids, wts, act, out, 2, 4, 1536, 2048, 8, true,
                                w.scratch->ptr, sb_ex);
            returns_false_clean("misaligned d_x arg pointer (+16B)", wg, wu, wd, reinterpret_cast<const float*>(
                                 reinterpret_cast<const uint8_t*>(dx) + 4), ids, wts, act, out, 2, 4, 1536, 2048, 8, true,
                                w.scratch->ptr, sb_ex);
            returns_false_clean("misaligned d_out (+4B)", wg, wu, wd, dx, ids, wts, act, out + 1, 2, 4, 1536, 2048, 8, true,
                                w.scratch->ptr, sb_ex);
            returns_false_clean("null d_act", wg, wu, wd, dx, ids, wts, nullptr, out, 2, 4, 1536, 2048, 8, true,
                                w.scratch->ptr, sb_ex);
            returns_false_clean("misaligned d_exp_ids (+1B)", wg, wu, wd, dx,
                                reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(ids) + 1), wts, act, out,
                                2, 4, 1536, 2048, 8, true, w.scratch->ptr, sb_ex);
            returns_false_clean("M=1 undersized/null scratch NOT required but misaligned w_down rejected", wg, wu, wd + 4, dx, ids, wts,
                                act, out, 1, 4, 1536, 2048, 8, true, nullptr, 0);

            // Out-of-order queue rejected cleanly.
            {
                sycl::queue ooq{ctx, dev};
                if (!ooq.is_in_order()) {
                    bool threw = false, ret = true;
                    try {
                        ret = m::try_launch_moe_q8p(ooq, wg, wu, wd, dx, ids, wts, act, out, 1, 4, 1536, 2048, 8, true, nullptr, 0);
                    } catch (...) {
                        threw = true;
                    }
                    ooq.wait_and_throw();
                    check(!ret && !threw, "out-of-order queue rejected with false");
                }
            }
            // Positive control after all negatives: valid launch still works and restores output away from sentinel.
            {
                const int M = 2, tk = 4, ne = 8, ff = 1536, K = 2048;
                MoeWork w2(q, M, tk, ne, ff, K, true);
                std::vector<float> hx, hw;
                std::vector<int32_t> hids;
                fill_x_vec(hx, M, K, 0xF001ull);
                fill_w_vec(hw, M, tk, 0xF002ull);
                fill_ids_valid(hids, M, tk, ne, 0xF003ull);
                q.memcpy(w2.x->ptr, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
                q.memcpy(w2.ids->ptr, hids.data(), hids.size() * sizeof(int32_t)).wait_and_throw();
                q.memcpy(w2.wts->ptr, hw.data(), hw.size() * sizeof(float)).wait_and_throw();
                const bool ok = launch_and_wait(q, sbank, w2, M, tk, ne, ff, K, true);
                std::vector<float> got(size_t(M) * size_t(K));
                q.memcpy(got.data(), w2.out->ptr, got.size() * sizeof(float)).wait_and_throw();
                bool any_changed = false;
                for (float f : got)
                    if (f != sentinel[0]) any_changed = true;
                check(ok && any_changed, "positive control after guard checks still computes valid MoE");
            }
        }

        // =============================================================================================================
        // 7. Cold-DRAM (64 MiB incompressible PRNG L2 flush per rep) & warm-L2 timing: 3 warmups + median of 10.
        //    Also verify M=1 perf routing output against the CPU oracle once before timing.
        // =============================================================================================================
        {
            const int ne = 64, ff = 1536, K = 2048, tk = 4;
            const size_t flush_bytes = size_t(64) * 1024 * 1024;
            DevMem d_flush(q, flush_bytes);
            {
                std::vector<uint8_t> prng_flush(flush_bytes);
                Rng rng(0xF1F1CACAull);
                for (size_t i = 0; i < flush_bytes; ++i) prng_flush[i] = rng.next_u8();
                q.memcpy(d_flush.ptr, prng_flush.data(), flush_bytes).wait_and_throw();
            }
            uint64_t* const flush_dev_ptr = d_flush.as<uint64_t>();
            const size_t flush_words = flush_bytes / sizeof(uint64_t);
            auto flush_l2 = [&]() {
                q.parallel_for(sycl::range<1>(flush_words), [=](sycl::id<1> idx) {
                    const size_t i = idx[0];
                    flush_dev_ptr[i] = (flush_dev_ptr[i] ^ (0x9E3779B97F4A7C15ull + static_cast<uint64_t>(i))) + 1ull;
                });
                q.wait_and_throw();
            };

            // M=1 exact FP32: 4 active experts of 64.
            {
                MoeWork w(q, 1, tk, ne, ff, K, true);
                std::vector<float> hx(static_cast<size_t>(K)), hw(static_cast<size_t>(tk));
                std::vector<int32_t> hids = {3, 19, 41, 58};
                Rng rng(0x1234001ull);
                for (float& f : hx) f = rng.next_float_sym(2.0f);
                for (float& f : hw) f = rng.next_float_sym(0.5f) + 0.6f;
                q.memcpy(w.x->ptr, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
                q.memcpy(w.ids->ptr, hids.data(), hids.size() * sizeof(int32_t)).wait_and_throw();
                q.memcpy(w.wts->ptr, hw.data(), hw.size() * sizeof(float)).wait_and_throw();

                std::vector<float> out(static_cast<size_t>(K)), ref(static_cast<size_t>(K));
                check(launch_and_wait(q, perf_bank, w, 1, tk, ne, ff, K, true), "perf M=1 warmup/parity launch ok");
                q.memcpy(out.data(), w.out->ptr, out.size() * sizeof(float)).wait_and_throw();
                cpu_moe_exact(perf_bank.gate_h.data(), perf_bank.up_h.data(), perf_bank.down_h.data(), ne, ff, K, tk, 1,
                              hx.data(), hids.data(), hw.data(), ref.data());
                const CmpStats cs = compare_f32(out.data(), ref.data(), out.size());
                std::cout << "[perf M=1 exact parity] word_mismatches=" << cs.word_mismatches << " relL2=" << cs.relL2 << "\n";
                check(exact_oracle_pass(cs), "perf M=1 exact output verified vs CPU oracle");

                auto call = [&]() {
                    return m::try_launch_moe_q8p(q, perf_bank.gate_d->as<uint8_t>(), perf_bank.up_d->as<uint8_t>(),
                                                 perf_bank.down_d->as<uint8_t>(), w.x->as<float>(), w.ids->as<int32_t>(),
                                                 w.wts->as<float>(), w.act->as<float>(), w.out->as<float>(), 1, tk, ff, K, ne,
                                                 true, w.scratch->ptr, 0);
                };
                for (int i = 0; i < 3; ++i) {
                    check(call(), "M=1 warmup launch ok");
                    q.wait_and_throw();
                }
                std::vector<double> cold_ms, warm_ms;
                bool all_ok = true;
                for (int r = 0; r < 10; ++r) {
                    flush_l2();
                    const auto t0 = Clock::now();
                    all_ok = call() && all_ok;
                    q.wait_and_throw();
                    cold_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                }
                q.wait_and_throw();
                for (int r = 0; r < 10; ++r) {
                    const auto t0 = Clock::now();
                    all_ok = call() && all_ok;
                    q.wait_and_throw();
                    warm_ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                }
                check(all_ok, "M=1 exact timed launches all returned true");
                const double cold = median_ms_vec(cold_ms), warm = median_ms_vec(warm_ms);
                const double bytes = 4.0 * 3.0 * double(m::q8p_expert_bytes(ff, K));
                std::cout << "[perf M=1 exact] active_bytes=" << (4 * 3 * m::q8p_expert_bytes(ff, K)) << "\n"
                          << "  cold-DRAM: ms/layer=" << cold << " ms x 38 layers=" << cold * 38.0
                          << " GB/s=" << (bytes / (cold * 1e-3) / 1e9) << "\n"
                          << "  warm-L2  : ms/layer=" << warm << " ms x 38 layers=" << warm * 38.0
                          << " GB/s=" << (bytes / (warm * 1e-3) / 1e9) << "\n";
            }

            // M=256 exact FP32 vs DPAS: all 64 experts active.
            {
                const int M = 256;
                MoeWork w(q, M, tk, ne, ff, K, false), we(q, M, tk, ne, ff, K, true);
                std::vector<float> hx, hw;
                std::vector<int32_t> hids(size_t(M * tk));
                for (int i = 0; i < M * tk; ++i) hids[size_t(i)] = static_cast<int32_t>(i % ne);
                fill_x_vec(hx, M, K, 0x25601ull);
                fill_w_vec(hw, M, tk, 0x25602ull);
                for (auto* ww : {&w, &we}) {
                    q.memcpy(ww->x->ptr, hx.data(), hx.size() * sizeof(float)).wait_and_throw();
                    q.memcpy(ww->ids->ptr, hids.data(), hids.size() * sizeof(int32_t)).wait_and_throw();
                    q.memcpy(ww->wts->ptr, hw.data(), hw.size() * sizeof(float)).wait_and_throw();
                }
                const size_t sb_ex = m::q8p_moe_scratch_bytes(M, tk, ne, ff, K, true);
                const size_t sb_dp = m::q8p_moe_scratch_bytes(M, tk, ne, ff, K, false);
                auto call_ex = [&]() {
                    return m::try_launch_moe_q8p(q, perf_bank.gate_d->as<uint8_t>(), perf_bank.up_d->as<uint8_t>(),
                                                 perf_bank.down_d->as<uint8_t>(), we.x->as<float>(), we.ids->as<int32_t>(),
                                                 we.wts->as<float>(), we.act->as<float>(), we.out->as<float>(), M, tk, ff, K, ne,
                                                 true, we.scratch->ptr, sb_ex);
                };
                auto call_dp = [&]() {
                    return m::try_launch_moe_q8p(q, perf_bank.gate_d->as<uint8_t>(), perf_bank.up_d->as<uint8_t>(),
                                                 perf_bank.down_d->as<uint8_t>(), w.x->as<float>(), w.ids->as<int32_t>(),
                                                 w.wts->as<float>(), w.act->as<float>(), w.out->as<float>(), M, tk, ff, K, ne,
                                                 false, w.scratch->ptr, sb_dp);
                };

                std::vector<double> ex_cold, ex_warm, dp_cold, dp_warm;
                bool all_ok = true;
                for (int i = 0; i < 3; ++i) {
                    all_ok = call_ex() && all_ok;
                    q.wait_and_throw();
                    all_ok = call_dp() && all_ok;
                    q.wait_and_throw();
                }
                for (int r = 0; r < 10; ++r) {
                    flush_l2();
                    auto t0 = Clock::now();
                    all_ok = call_ex() && all_ok;
                    q.wait_and_throw();
                    ex_cold.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());

                    flush_l2();
                    t0 = Clock::now();
                    all_ok = call_dp() && all_ok;
                    q.wait_and_throw();
                    dp_cold.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                }
                for (int r = 0; r < 10; ++r) {
                    auto t0 = Clock::now();
                    all_ok = call_ex() && all_ok;
                    q.wait_and_throw();
                    ex_warm.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                }
                for (int r = 0; r < 10; ++r) {
                    auto t0 = Clock::now();
                    all_ok = call_dp() && all_ok;
                    q.wait_and_throw();
                    dp_warm.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
                }
                check(all_ok, "M=256 exact & DPAS timed launches all returned true");
                const double ex_c = median_ms_vec(ex_cold), ex_w = median_ms_vec(ex_warm);
                const double dp_c = median_ms_vec(dp_cold), dp_w = median_ms_vec(dp_warm);
                const double bytes = 64.0 * 3.0 * double(m::q8p_expert_bytes(ff, K));
                std::cout << "[perf M=256 exact FP32] all-64-active weight bytes=" << uint64_t(bytes) << "\n"
                          << "  cold-DRAM: ms/layer=" << ex_c << " ms x 38 layers=" << ex_c * 38.0
                          << " GB/s=" << (bytes / (ex_c * 1e-3) / 1e9) << "\n"
                          << "  warm-L2  : ms/layer=" << ex_w << " ms x 38 layers=" << ex_w * 38.0
                          << " GB/s=" << (bytes / (ex_w * 1e-3) / 1e9) << "\n"
                          << "[perf M=256 DPAS INT8] all-64-active weight bytes=" << uint64_t(bytes) << "\n"
                          << "  cold-DRAM: ms/layer=" << dp_c << " ms x 38 layers=" << dp_c * 38.0
                          << " GB/s=" << (bytes / (dp_c * 1e-3) / 1e9) << " DPAS/Exact speedup=" << (ex_c / dp_c) << "x\n"
                          << "  warm-L2  : ms/layer=" << dp_w << " ms x 38 layers=" << dp_w * 38.0
                          << " GB/s=" << (bytes / (dp_w * 1e-3) / 1e9) << " DPAS/Exact speedup=" << (ex_w / dp_w) << "x\n";
            }
        }

        q.wait_and_throw();
    } catch (const std::exception& e) {
        std::cerr << "UNCAUGHT EXCEPTION: " << e.what() << "\n";
        ++g_failures;
    } catch (...) {
        std::cerr << "UNCAUGHT UNKNOWN EXCEPTION\n";
        ++g_failures;
    }

    if (g_failures == 0 && g_skipped == 0) {
        std::cout << "GPU_LFM3_Q8P_MOE PASS checks=" << g_checks << " failures=0 skipped=0\n";
        return 0;
    }
    std::cout << "GPU_LFM3_Q8P_MOE FAIL checks=" << g_checks << " failures=" << g_failures << " skipped=" << g_skipped << "\n";
    return 1;
}
