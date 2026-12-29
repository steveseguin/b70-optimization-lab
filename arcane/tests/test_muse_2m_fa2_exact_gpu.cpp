// Wave-2M Stage 1 (Track B): decoupled 0-ULP parity + refusal + cold-DRAM ABBA test for
// b70::muse::fa2_128_exact_ok / try_launch_fa2_128_exact against GqaFlashAttnExtXmxKernel<false, 128, 4>.
//
// Decoupled by design: includes ONLY <sycl/sycl.hpp>, xe2_gqa_fa_xmx_ext.hpp, muse_glimmer_fa2_128.hpp and
// standard headers (NO xe2_gemv.hpp, NO muse_glimmer_graph.hpp). All test data is generated on the CPU and
// moved with q.memcpy / q.memset, so the binary instantiates only the reference and exact kernels.
//
// CLI: --no-bench   --rounds N (default 5)
// Exit 0 iff failures == 0, printing: GPU_MUSE_2M PASS checks=... failures=0

#include <sycl/sycl.hpp>
#include "xe2_gqa_fa_xmx_ext.hpp"
#include "muse_glimmer_fa2_128.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {

constexpr int kHD = 128;
constexpr size_t kFlushBytes = size_t(128) << 20;  // 128 MiB L2 flush
constexpr int kLayers = 13;                        // global-attention layers of Muse (unit of us/L)
constexpr uint32_t kGuardWord = 0x7e7e7e7eu;       // 0x7e byte canary
constexpr size_t kGuardWords = 1024;               // 4 KiB canary past M * n_heads * 128 floats

constexpr int kMaxM = 512;
constexpr int kMaxNH = 32;
constexpr int kMaxKVH = 2;
constexpr int kMaxPos0 = 4096;
constexpr int kKvPadKeys = 64;  // extra keys past pos0 + M filled with NaN (never visible to any query)

int checks = 0;
int failures = 0;
long long nan_pair_count = 0;
long long nan_sign_diffs = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        ++failures;
        if (failures <= 80) std::printf("FAIL %s\n", what.c_str());
    }
}

struct Rng {
    uint32_t s;
    explicit Rng(uint32_t seed) : s(seed ? seed : 0x9e3779b9u) {}
    uint32_t u32() {
        s ^= s << 13;
        s ^= s >> 17;
        s ^= s << 5;
        return s;
    }
    float u01() { return (float(u32() >> 8) + 0.5f) * 0x1p-24f; }
    float normal() {
        const float u1 = u01();
        const float u2 = u01();
        return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.283185307179586f * u2);
    }
};

sycl::half half_from_bits(uint16_t b) {
    sycl::half h;
    std::memcpy(&h, &b, 2);
    return h;
}

bool is_nan_bits(uint32_t u) {
    return ((u & 0x7f800000u) == 0x7f800000u) && ((u & 0x007fffffu) != 0u);
}

long long ulp_diff(uint32_t a, uint32_t b) {
    if (is_nan_bits(a) || is_nan_bits(b)) return -1;
    auto ord = [](uint32_t u) -> int64_t {
        return (u & 0x80000000u) ? (int64_t(0x80000000u) - int64_t(u))
                                 : int64_t(u) + int64_t(0x80000000u);
    };
    const int64_t d = ord(a) - ord(b);
    return (long long)(d < 0 ? -d : d);
}

template <class T>
struct DevBuf {
    sycl::queue& q;
    T* p = nullptr;
    size_t n = 0;
    DevBuf(sycl::queue& qq, size_t count) : q(qq), n(count) {
        p = sycl::malloc_device<T>(count, q);
        if (!p) throw std::bad_alloc();
    }
    ~DevBuf() {
        if (p) sycl::free(p, q);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void put(const T* src, size_t count) { q.memcpy(p, src, count * sizeof(T)).wait_and_throw(); }
    void get(T* dst, size_t count) { q.memcpy(dst, p, count * sizeof(T)).wait_and_throw(); }
};

enum class Pattern { Normal = 0, LargeLogits, TinyNeg, NegZero, NanInf, kCount };

const char* pattern_name(Pattern p) {
    switch (p) {
        case Pattern::Normal: return "normal";
        case Pattern::LargeLogits: return "large_logits";
        case Pattern::TinyNeg: return "tiny_neg";
        case Pattern::NegZero: return "negzero";
        case Pattern::NanInf: return "nan_inf";
        default: return "?";
    }
}

struct CaseCfg {
    int M, pos0, n_heads, n_kv_heads, swa;
    Pattern pat;
    float scale;
};

void launch_ref(sycl::queue& q, const float* Q, const sycl::half* k, const sycl::half* v, float* out,
                int M, int pos0, int n_heads, int n_kv_heads, int swa, float scale) {
    b70::detail::launch_gqa_fa_xmx_ext_kernel<false, 128, 4>(
        q, Q, k, v, nullptr, nullptr, nullptr, nullptr, out,
        M, pos0, n_heads, n_kv_heads, n_heads / n_kv_heads, scale, swa, ::b70::prof_emit);
}

bool launch_exact(sycl::queue& q, const float* Q, const sycl::half* k, const sycl::half* v, float* out,
                  int M, int pos0, int n_heads, int n_kv_heads, int swa, float scale, sycl::event* ev = nullptr) {
    return b70::muse::try_launch_fa2_128_exact(q, Q, k, v, out, M, pos0, n_heads, n_kv_heads, swa, scale, ev);
}

// Strict bit equality on all non-NaN floats (memcmp == 0, including +0/-0 sign); NaN vs NaN is accepted with
// sign-bit differences logged separately; NaN vs non-NaN is a failure.
bool compare_parity(const float* got, const float* ref, size_t out_floats, const CaseCfg& c,
                    std::string& first_err) {
    const uint32_t* gb = reinterpret_cast<const uint32_t*>(got);
    const uint32_t* rb = reinterpret_cast<const uint32_t*>(ref);
    bool ok = true;
    bool printed = false;
    long long local_pairs = 0, local_sign = 0;
    for (size_t i = 0; i < out_floats; ++i) {
        if (is_nan_bits(gb[i]) && is_nan_bits(rb[i])) {
            ++local_pairs;
            if (((gb[i] ^ rb[i]) & 0x80000000u) != 0) ++local_sign;
            continue;
        }
        if (std::memcmp(got + i, ref + i, sizeof(float)) != 0) {
            ok = false;
            if (!printed) {
                printed = true;
                const size_t per_row = size_t(c.n_heads) * kHD;
                const int m = int(i / per_row);
                const size_t rem = i % per_row;
                const int qh = int(rem / kHD);
                const int d = int(rem % kHD);
                char buf[512];
                std::snprintf(buf, sizeof(buf),
                              "m=%d qh=%d d=%d got_hex=0x%08x ref_hex=0x%08x ulp=%lld got=%g ref=%g "
                              "(M=%d pos0=%d swa=%d H=%d KV=%d pat=%s scale=%.8g)",
                              m, qh, d, gb[i], rb[i], ulp_diff(gb[i], rb[i]), double(got[i]), double(ref[i]),
                              c.M, c.pos0, c.swa, c.n_heads, c.n_kv_heads, pattern_name(c.pat), double(c.scale));
                first_err = buf;
            }
        }
    }
    nan_pair_count += local_pairs;
    nan_sign_diffs += local_sign;
    return ok;
}

// ---- Part A: refusals and alignment ----------------------------------------------------------------------
void part_a_refusal(sycl::queue& q, float* d_Q, sycl::half* d_K, sycl::half* d_V, float* d_out) {
    std::printf("== Part A: refusal & alignment checks\n");
    const int M = 32, pos0 = 64, H = 32, KV = 2, swa = 2048;
    const float scale = 1.0f / std::sqrt(128.0f);
    const size_t out_floats = size_t(M) * H * kHD;
    const size_t buf_words = out_floats + kGuardWords;

    check(b70::muse::fa2_128_exact_ok(d_Q, d_K, d_V, d_out, M, pos0, H, KV, swa),
          "Part A positive control fa2_128_exact_ok should be true");
    check(b70::muse::fa2_128_exact_ok(d_Q, d_K, d_V, d_out, 1, 0, 16, 2, 0),
          "Part A M=1 swa=0 TP2 fa2_128_exact_ok should be true");

    struct BadCase {
        const char* name;
        const float* Q;
        const sycl::half* k;
        const sycl::half* v;
        float* out;
        int M, pos0, H, KV, swa;
    };
    const auto off1 = [](const void* p) -> const char* { return reinterpret_cast<const char*>(p) + 1; };
    const std::vector<BadCase> cases = {
        {"null Q", nullptr, d_K, d_V, d_out, M, pos0, H, KV, swa},
        {"null k_f16", d_Q, nullptr, d_V, d_out, M, pos0, H, KV, swa},
        {"null v_f16", d_Q, d_K, nullptr, d_out, M, pos0, H, KV, swa},
        {"null out", d_Q, d_K, d_V, nullptr, M, pos0, H, KV, swa},
        {"misaligned Q (+1B)", reinterpret_cast<const float*>(off1(d_Q)), d_K, d_V, d_out, M, pos0, H, KV, swa},
        {"misaligned k_f16 (+1B)", d_Q, reinterpret_cast<const sycl::half*>(off1(d_K)), d_V, d_out, M, pos0, H, KV, swa},
        {"misaligned v_f16 (+1B)", d_Q, d_K, reinterpret_cast<const sycl::half*>(off1(d_V)), d_out, M, pos0, H, KV, swa},
        {"misaligned out (+1B)", d_Q, d_K, d_V, reinterpret_cast<float*>(const_cast<char*>(off1(d_out))), M, pos0, H, KV, swa},
        {"M == 0", d_Q, d_K, d_V, d_out, 0, pos0, H, KV, swa},
        {"M == -1", d_Q, d_K, d_V, d_out, -1, pos0, H, KV, swa},
        {"pos0 == -1", d_Q, d_K, d_V, d_out, M, -1, H, KV, swa},
        {"n_heads == 0", d_Q, d_K, d_V, d_out, M, pos0, 0, KV, swa},
        {"n_kv_heads == 0", d_Q, d_K, d_V, d_out, M, pos0, H, 0, swa},
        {"n_heads % n_kv_heads != 0 (33%2)", d_Q, d_K, d_V, d_out, M, pos0, 33, 2, swa},
        {"n_heads % n_kv_heads != 0 (30%7)", d_Q, d_K, d_V, d_out, M, pos0, 30, 7, swa},
        {"swa_window == -1", d_Q, d_K, d_V, d_out, M, pos0, H, KV, -1},
    };

    std::vector<uint32_t> words(buf_words);
    for (const auto& bc : cases) {
        check(!b70::muse::fa2_128_exact_ok(bc.Q, bc.k, bc.v, bc.out, bc.M, bc.pos0, bc.H, bc.KV, bc.swa),
              std::string("fa2_128_exact_ok must refuse ") + bc.name);

        q.memset(d_out, 0x7e, buf_words * sizeof(float)).wait_and_throw();
        const bool launched = launch_exact(q, bc.Q, bc.k, bc.v, bc.out, bc.M, bc.pos0, bc.H, bc.KV, bc.swa, scale);
        q.wait_and_throw();
        check(!launched, std::string("try_launch_fa2_128_exact must return false for ") + bc.name);
        if (bc.out == d_out) {
            q.memcpy(words.data(), d_out, buf_words * sizeof(uint32_t)).wait_and_throw();
            bool untouched = true;
            for (uint32_t w : words) untouched = untouched && (w == kGuardWord);
            check(untouched, std::string("refused launch wrote to out for ") + bc.name);
        }
    }
    std::printf("Part A done: checks=%d failures=%d\n", checks, failures);
}

// ---- Part A2: the ESIMD exp of the exact kernel against sycl::exp, for all 2^32 arguments -------------------
struct ExpRef {
    uint32_t base;
    float* out;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const uint32_t i = uint32_t(it.get_global_id(0));
        out[i] = sycl::exp(sycl::bit_cast<float>(base + i));
    }
};
struct ExpExact {
    uint32_t base;
    float* out;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    [[__sycl_detail__::add_ir_attributes_function(
        "sycl-floating-point-control",
        sycl::ext::intel::experimental::fp_mode::round_to_nearest | sycl::ext::intel::experimental::fp_mode::denorm_allow)]]
    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        const uint32_t i = uint32_t(it.get_global_id(0)) * 32u;
        es::simd<uint32_t, 32> bits(base + i, 1u);
        es::simd<float, 32> x = bits.template bit_cast_view<float>().read();
        es::block_store<float, 32>(out + i, b70::muse::fa2_exact::exp<32>(x));
    }
};
void part_a2_exp(sycl::queue& q) {
    constexpr size_t n = size_t(1) << 26;
    DevBuf<float> ref(q, n), got(q, n);
    DevBuf<uint64_t> bad(q, 1);
    uint64_t total = 0;
    for (uint32_t t = 0; t < 64; ++t) {
        const uint32_t *a = reinterpret_cast<const uint32_t*>(ref.p), *b = reinterpret_cast<const uint32_t*>(got.p);
        q.parallel_for(sycl::nd_range<1>(n, 64), ExpRef{t << 26, ref.p});
        q.parallel_for(sycl::nd_range<1>(n / 32, 8), ExpExact{t << 26, got.p});
        q.memset(bad.p, 0, sizeof(uint64_t));
        q.parallel_for(sycl::range<1>(n), sycl::reduction(bad.p, sycl::plus<>()), [=](sycl::id<1> i, auto& sum) {
            const bool nan = (a[i] & 0x7fffffffu) > 0x7f800000u && (b[i] & 0x7fffffffu) > 0x7f800000u;
            if (a[i] != b[i] && !nan) sum.combine(uint64_t(1));
        });
        uint64_t one = 0;
        bad.get(&one, 1);
        total += one;
    }
    std::printf("Part A2 exp: %llu differences in 2^32 arguments\n", (unsigned long long)total);
    check(total == 0, "Part A2 fa2_exact::exp differs from sycl::exp");
}

// ---- Part B: strict 0-ULP parity -------------------------------------------------------------------------
struct PatternData {
    std::vector<float> Q;       // kMaxM * kMaxNH * kHD
    std::vector<sycl::half> K;  // max_keys * kMaxKVH * kHD
    std::vector<sycl::half> V;
};

PatternData make_pattern_data(Pattern pat, int max_keys) {
    PatternData pd;
    pd.Q.resize(size_t(kMaxM) * kMaxNH * kHD);
    pd.K.resize(size_t(max_keys) * kMaxKVH * kHD);
    pd.V.resize(size_t(max_keys) * kMaxKVH * kHD);

    auto fill_range = [](size_t begin, size_t end, const std::function<void(size_t)>& fn) {
        const size_t nth = 8;
        if (end - begin < nth) {
            for (size_t i = begin; i < end; ++i) fn(i);
            return;
        }
        std::vector<std::thread> pool;
        for (size_t t = 0; t < nth; ++t) {
            pool.emplace_back([=, &fn]() {
                for (size_t i = begin + (end - begin) * t / nth; i < begin + (end - begin) * (t + 1) / nth; ++i) fn(i);
            });
        }
        for (auto& t : pool) t.join();
    };

    const size_t qn = pd.Q.size();
    fill_range(0, qn, [&](size_t i) {
        Rng r(uint32_t(i * 2654435761ull) ^ (0x12340000u + uint32_t(pat) * 977u));
        float v = r.normal();
        if (pat == Pattern::LargeLogits) v *= 16.0f;
        if (pat == Pattern::TinyNeg) v *= 1e-3f;
        pd.Q[i] = v;
    });

    const size_t kn = pd.K.size();
    fill_range(0, kn, [&](size_t i) {
        Rng r(uint32_t(i * 2246822519ull) ^ (0x56780000u + uint32_t(pat) * 977u));
        float kv = r.normal(), vv = r.normal();
        if (pat == Pattern::LargeLogits) { kv *= 16.0f; vv *= 2.0f; }
        if (pat == Pattern::TinyNeg) { kv *= 1e-3f; vv *= 1e-2f; }
        pd.K[i] = static_cast<sycl::half>(kv);
        pd.V[i] = static_cast<sycl::half>(vv);
    });

    if (pat == Pattern::LargeLogits) {
        // Exact K ties: every 7th key starting at 3 copies key 0 bit-for-bit.
        for (int t = 3; t < max_keys; t += 7) {
            for (size_t d = 0; d < size_t(kMaxKVH) * kHD; ++d)
                pd.K[size_t(t) * kMaxKVH * kHD + d] = pd.K[d];
        }
    }

    if (pat == Pattern::TinyNeg) {
        // Strongly negative dot products (Q = -K direction on some rows) -> exp(x - nmax) underflow.
        for (int m = 0; m < kMaxM; ++m) {
            if (m % 4 == 2) {
                for (int h = 0; h < kMaxNH; ++h) {
                    for (int d = 0; d < kHD; ++d) {
                        const float k0 = static_cast<float>(
                            pd.K[(size_t(m % 512) * kMaxKVH + (h % kMaxKVH)) * kHD + d]);
                        pd.Q[(size_t(m) * kMaxNH + h) * kHD + d] = -k0 * 64.0f;
                    }
                }
            }
        }
    }

    if (pat == Pattern::NegZero) {
        for (size_t i = 0; i < pd.Q.size(); i += 3) pd.Q[i] = -0.0f;
        for (size_t i = 0; i < pd.K.size(); i += 5) pd.K[i] = half_from_bits(0x8000u);  // -0.0 half
        for (size_t i = 0; i < pd.V.size(); i += 3) pd.V[i] = half_from_bits(0x8000u);
    }

    if (pat == Pattern::NanInf) {
        const uint16_t special_h[4] = {0x7e00u, 0x7c00u, 0xfc00u, 0x8000u};  // NaN, +Inf, -Inf, -0
        for (int t = max_keys - kKvPadKeys; t < max_keys; ++t) {
            for (size_t d = 0; d < size_t(kMaxKVH) * kHD; ++d) {
                pd.K[size_t(t) * kMaxKVH * kHD + d] = half_from_bits(0x7e00u);
                pd.V[size_t(t) * kMaxKVH * kHD + d] = half_from_bits(special_h[d % 4]);
            }
        }
        for (size_t i = 0; i < pd.Q.size(); i += 17) pd.Q[i] = -0.0f;
        for (int m = 0; m < kMaxM; m += 16) {
            for (int h = 0; h < kMaxNH; h += 5) {
                pd.Q[(size_t(m) * kMaxNH + h) * kHD + (m % kHD)] = std::numeric_limits<float>::quiet_NaN();
                pd.Q[(size_t(m) * kMaxNH + h) * kHD + ((m + 7) % kHD)] = std::numeric_limits<float>::infinity();
            }
        }
    }
    return pd;
}

void run_parity_case(sycl::queue& q, const CaseCfg& c, const PatternData& pd, float* d_Q, sycl::half* d_K,
                     sycl::half* d_V, float* d_out_ref, float* d_out_exact) {
    const size_t q_floats = size_t(c.M) * c.n_heads * kHD;
    const size_t out_floats = size_t(c.M) * c.n_heads * kHD;
    const size_t buf_words = out_floats + kGuardWords;
    const size_t valid_keys = size_t(c.pos0 + c.M);
    const size_t valid_kv_halves = valid_keys * size_t(c.n_kv_heads) * kHD;
    const size_t kv_dim = size_t(c.n_kv_heads) * kHD;

    q.memcpy(d_Q, pd.Q.data(), q_floats * sizeof(float));
    q.memcpy(d_K, pd.K.data(), valid_kv_halves * sizeof(sycl::half));
    q.memcpy(d_V, pd.V.data(), valid_kv_halves * sizeof(sycl::half));
    // Poison the 64 keys immediately past pos0 + M - 1 with NaN K and NaN/Inf/-0 V in EVERY pattern so any
    // unmasked tail-tile read (k > max_k) leaks NaN into exact's output while ref zero-fills them.
    std::vector<sycl::half> pk_pad(kKvPadKeys * kv_dim), pv_pad(kKvPadKeys * kv_dim);
    const uint16_t vbits[4] = {0x7e00u, 0x7c00u, 0xfc00u, 0x8000u};
    for (size_t i = 0; i < pk_pad.size(); ++i) {
        pk_pad[i] = half_from_bits(0x7e00u);
        pv_pad[i] = half_from_bits(vbits[i % 4]);
    }
    q.memcpy(d_K + valid_kv_halves, pk_pad.data(), pk_pad.size() * sizeof(sycl::half));
    q.memcpy(d_V + valid_kv_halves, pv_pad.data(), pv_pad.size() * sizeof(sycl::half));

    q.memset(d_out_ref, 0x7e, buf_words * sizeof(float));
    launch_ref(q, d_Q, d_K, d_V, d_out_ref, c.M, c.pos0, c.n_heads, c.n_kv_heads, c.swa, c.scale);

    q.memset(d_out_exact, 0x7e, buf_words * sizeof(float));
    sycl::event ev;
    const bool launched = launch_exact(q, d_Q, d_K, d_V, d_out_exact, c.M, c.pos0, c.n_heads,
                                       c.n_kv_heads, c.swa, c.scale, &ev);
    q.wait_and_throw();

    char tag[256];
    std::snprintf(tag, sizeof(tag), "M=%d pos0=%d swa=%d H=%d KV=%d pat=%s scale=%.8g",
                  c.M, c.pos0, c.swa, c.n_heads, c.n_kv_heads, pattern_name(c.pat), double(c.scale));
    check(launched, std::string("Part B try_launch_fa2_128_exact returned false for valid case ") + tag);

    std::vector<float> h_ref(buf_words), h_exact(buf_words);
    q.memcpy(h_ref.data(), d_out_ref, buf_words * sizeof(float));
    q.memcpy(h_exact.data(), d_out_exact, buf_words * sizeof(float));
    q.wait_and_throw();

    bool canary_ok = true;
    size_t first_bad_guard = 0;
    for (size_t i = out_floats; i < buf_words; ++i) {
        uint32_t w = 0;
        std::memcpy(&w, &h_exact[i], 4);
        if (w != kGuardWord && canary_ok) { canary_ok = false; first_bad_guard = i - out_floats; }
    }
    check(canary_ok, std::string("Part B 0x7e guard canary overwritten at guard offset ") +
                         std::to_string(first_bad_guard) + " " + tag);

    std::string err;
    const bool same = compare_parity(h_exact.data(), h_ref.data(), out_floats, c, err);
    ++checks;
    if (!same) {
        ++failures;
        if (failures <= 80) std::printf("FAIL parity %s | %s\n", err.c_str(), tag);
    }
}

void part_b_parity(sycl::queue& q, float* d_Q, sycl::half* d_K, sycl::half* d_V, float* d_out_ref,
                   float* d_out_exact) {
    const auto t0 = std::chrono::steady_clock::now();
    std::printf("== Part B: strict 0-ULP parity vs GqaFlashAttnExtXmxKernel<false, 128, 4>\n");
    std::fflush(stdout);
    const int max_keys = kMaxPos0 + kMaxM + kKvPadKeys;

    std::vector<CaseCfg> cases;
    const int Ms[] = {1, 7, 8, 9, 32, 33, 39, 64, 204, 256, 512};
    const int pos0s[] = {0, 1, 15, 31, 32, 2047, 2048, 4096};
    const int swas[] = {0, 2048};
    const int head_pairs[][2] = {{32, 2}, {16, 2}};
    const float kStdScale = 1.0f / std::sqrt(128.0f);

    // 1. Core normal sweep: all M x pos0 x swa x head configs (352 cases).
    for (const auto& hp : head_pairs)
        for (int swa : swas)
            for (int pos0 : pos0s)
                for (int M : Ms)
                    cases.push_back({M, pos0, hp[0], hp[1], swa, Pattern::Normal, kStdScale});

    // 2. Large logits (exp saturation + exact logit ties).
    for (const auto& hp : head_pairs)
        for (int swa : swas)
            for (int pos0 : {0, 31, 2047, 4096})
                for (int M : {7, 33, 256, 512})
                    cases.push_back({M, pos0, hp[0], hp[1], swa, Pattern::LargeLogits, kStdScale});

    // 3. Tiny / strongly negative logits (exp underflow) + tiny scale variant.
    for (const auto& hp : head_pairs)
        for (int swa : swas)
            for (int pos0 : {1, 15, 32, 2048})
                for (int M : {8, 9, 39, 204})
                    cases.push_back({M, pos0, hp[0], hp[1], swa, Pattern::TinyNeg, 0.25f});
    for (const auto& hp : head_pairs)
        for (int M : {1, 8, 33, 256})
            cases.push_back({M, 63, hp[0], hp[1], 2048, Pattern::TinyNeg, 1e-4f});

    // 4. SWA window edges: non-32-aligned min_k, tiny windows, boundary windows, mixed with normal data.
    const int edge_swa[] = {1, 2, 16, 31, 32, 33, 64, 2047, 2048};
    int esi = 0;
    for (const auto& hp : head_pairs)
        for (int M : {1, 7, 8, 9, 33, 39})
            for (int pos0 : {0, 31, 32, 2047, 2048})
                cases.push_back({M, pos0, hp[0], hp[1], edge_swa[esi++ % 9], Pattern::Normal, kStdScale});

    // 5. -0.0f sign-bit parity.
    for (const auto& hp : head_pairs)
        for (int swa : swas)
            for (int pos0 : {0, 32, 2048})
                for (int M : {7, 32, 39, 64})
                    cases.push_back({M, pos0, hp[0], hp[1], swa, Pattern::NegZero, kStdScale});

    // 6. NaN / +-Inf / -0.0 edge cases (NaN-poisoned tail keys + Q specials).
    for (const auto& hp : head_pairs)
        for (int swa : swas)
            for (int pos0 : {0, 31, 2048})
                for (int M : {8, 33, 39, 256})
                    cases.push_back({M, pos0, hp[0], hp[1], swa, Pattern::NanInf, kStdScale});

    // Pre-build each pattern's master data once; cases run grouped by pattern.
    std::vector<std::unique_ptr<PatternData>> masters(static_cast<size_t>(Pattern::kCount));
    for (size_t pi = 0; pi < size_t(Pattern::kCount); ++pi) {
        masters[pi] = std::make_unique<PatternData>(make_pattern_data(static_cast<Pattern>(pi), max_keys));
    }
    for (size_t pi = 0; pi < size_t(Pattern::kCount); ++pi) {
        const PatternData& pd = *masters[pi];
        for (const CaseCfg& c : cases) {
            if (static_cast<size_t>(c.pat) != pi) continue;
            run_parity_case(q, c, pd, d_Q, d_K, d_V, d_out_ref, d_out_exact);
        }
    }

    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("Part B done: %zu cases in %.3f s, nan_pairs=%lld nan_sign_diffs=%lld checks=%d failures=%d\n",
                cases.size(), sec, nan_pair_count, nan_sign_diffs, checks, failures);
    std::fflush(stdout);
}

// ---- Part C: cold-DRAM ABBA ------------------------------------------------------------------------------
double median_of(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2.0;
}

void part_c_bench(sycl::queue& q, int rounds) {
    std::printf("== Part C: cold-DRAM ABBA (128 MiB L2 flush, rounds=%d, %d layers)\n", rounds, kLayers);
    std::fflush(stdout);
    const int n_kv_heads = 2, n_heads = 32;
    const int bench_rows = 8192 + kMaxM + 64;
    const size_t kv_halves = size_t(bench_rows) * n_kv_heads * kHD;
    const size_t q_floats_max = size_t(kMaxM) * n_heads * kHD;
    const size_t out_floats_max = q_floats_max + 1024;

    std::vector<std::unique_ptr<DevBuf<sycl::half>>> k_l, v_l;
    std::vector<std::unique_ptr<DevBuf<float>>> q_l, o_l;
    for (int l = 0; l < kLayers; ++l) {
        k_l.push_back(std::make_unique<DevBuf<sycl::half>>(q, kv_halves));
        v_l.push_back(std::make_unique<DevBuf<sycl::half>>(q, kv_halves));
        q_l.push_back(std::make_unique<DevBuf<float>>(q, q_floats_max));
        o_l.push_back(std::make_unique<DevBuf<float>>(q, out_floats_max));
    }
    DevBuf<uint8_t> flush(q, kFlushBytes);

    std::vector<sycl::half> hk(kv_halves), hv(kv_halves);
    std::vector<float> hq(q_floats_max);
    {
        std::vector<std::thread> ths;
        const size_t nth = 8;
        for (size_t t = 0; t < nth; ++t) {
            ths.emplace_back([&, t]() {
                for (size_t i = t; i < hk.size(); i += nth) {
                    Rng rk(uint32_t(i * 2654435761ull) ^ 0x9e3779b9u);
                    hk[i] = static_cast<sycl::half>(rk.normal() * 0.5f);
                    hv[i] = static_cast<sycl::half>(rk.normal() * 0.5f);
                }
                for (size_t i = t; i < hq.size(); i += nth) {
                    Rng rq(uint32_t(i * 2246822519ull) ^ 0x85ebca6bu);
                    hq[i] = rq.normal();
                }
            });
        }
        for (auto& t : ths) t.join();
    }
    for (int l = 0; l < kLayers; ++l) {
        k_l[l]->put(hk.data(), kv_halves);
        v_l[l]->put(hv.data(), kv_halves);
        q_l[l]->put(hq.data(), q_floats_max);
        q.memset(o_l[l]->p, 0, out_floats_max * sizeof(float));
    }
    q.wait_and_throw();

    const float scale = 1.0f / std::sqrt(128.0f);
    for (int swa : {0, 2048})
        for (int M : {256, 512})
            for (int pos0 : {0, 2048, 4096, 8192}) {
                std::vector<double> t_ref, t_exact;
                for (int round = -1; round < rounds; ++round) {
                    for (int step = 0; step < 4; ++step) {  // ABBA: ref, exact, exact, ref
                        const int arm = (step == 0 || step == 3) ? 0 : 1;
                        q.memset(flush.p, 0x5a ^ (step & 1), kFlushBytes).wait_and_throw();
                        const auto start = std::chrono::steady_clock::now();
                        for (int l = 0; l < kLayers; ++l) {
                            if (arm == 0) {
                                launch_ref(q, q_l[l]->p, k_l[l]->p, v_l[l]->p, o_l[l]->p, M, pos0, n_heads,
                                           n_kv_heads, swa, scale);
                            } else {
                                const bool ok = launch_exact(q, q_l[l]->p, k_l[l]->p, v_l[l]->p, o_l[l]->p,
                                                            M, pos0, n_heads, n_kv_heads, swa, scale);
                                if (!ok) throw std::runtime_error("Part C try_launch_fa2_128_exact returned false");
                            }
                        }
                        q.wait_and_throw();
                        const double us = std::chrono::duration<double, std::micro>(
                                              std::chrono::steady_clock::now() - start)
                                              .count() / kLayers;
                        if (round >= 0) (arm == 0 ? t_ref : t_exact).push_back(us);
                    }
                }
                const double ref_us = median_of(t_ref), exact_us = median_of(t_exact);
                const double ratio = ref_us / exact_us;
                const int first_min_k = (swa > 0 && pos0 >= swa) ? (pos0 - swa + 1) : 0;
                const double kv_bytes = double(pos0 + M - first_min_k) * n_kv_heads * kHD * 2 * sizeof(sycl::half);
                const double q_bytes = double(M) * n_heads * kHD * sizeof(float);
                const double bytes_per_l = kv_bytes + q_bytes;
                const double ref_gbs = bytes_per_l / (ref_us * 1e-6) / 1e9;
                const double exact_gbs = bytes_per_l / (exact_us * 1e-6) / 1e9;
                std::printf("ABBA M=%d pos0=%d swa=%d | ref %8.1f us/L (%.1f GB/s) | exact %8.1f us/L (%.1f GB/s) "
                            "| ratio(ref/exact)=%.3f\n",
                            M, pos0, swa, ref_us, ref_gbs, exact_us, exact_gbs, ratio);
                std::fflush(stdout);
            }
}

}  // namespace

int main(int argc, char** argv) {
    bool bench = true;
    int rounds = 5;
    try {
        for (int i = 1; i < argc; ++i) {
            const std::string a = argv[i];
            if (a == "--no-bench") bench = false;
            else if (a == "--rounds" && i + 1 < argc) rounds = std::max(1, std::atoi(argv[++i]));
            else if (a.rfind("--rounds=", 0) == 0) rounds = std::max(1, std::atoi(a.c_str() + 9));
            else throw std::invalid_argument("unknown argument " + a);
        }

        sycl::queue q(sycl::gpu_selector_v,
                      [](sycl::exception_list l) {
                          for (auto& e : l) std::rethrow_exception(e);
                      },
                      sycl::property::queue::in_order{});
        const auto dev_name = q.get_device().get_info<sycl::info::device::name>();
        std::printf("DEV %s driver %s in_order=%d\n", dev_name.c_str(),
                    q.get_device().get_info<sycl::info::device::driver_version>().c_str(),
                    int(q.is_in_order()));
        std::fflush(stdout);

        const int max_keys = kMaxPos0 + kMaxM + kKvPadKeys;
        DevBuf<float> d_Q(q, size_t(kMaxM) * kMaxNH * kHD);
        DevBuf<sycl::half> d_K(q, size_t(max_keys) * kMaxKVH * kHD);
        DevBuf<sycl::half> d_V(q, size_t(max_keys) * kMaxKVH * kHD);
        DevBuf<float> d_out_ref(q, size_t(kMaxM) * kMaxNH * kHD + kGuardWords);
        DevBuf<float> d_out_exact(q, size_t(kMaxM) * kMaxNH * kHD + kGuardWords);

        // Make sure Part A's valid baseline buffers hold real finite numbers and NaN-poisoned pad keys.
        {
            const int max_rows = max_keys;
            std::vector<sycl::half> k0(size_t(max_rows) * kMaxKVH * kHD, sycl::half(0.25f));
            std::vector<sycl::half> v0(size_t(max_rows) * kMaxKVH * kHD, sycl::half(0.5f));
            std::vector<float> q0(size_t(kMaxM) * kMaxNH * kHD, 0.125f);
            d_Q.put(q0.data(), q0.size());
            d_K.put(k0.data(), k0.size());
            d_V.put(v0.data(), v0.size());
            q.wait_and_throw();
        }

        part_a_refusal(q, d_Q.p, d_K.p, d_V.p, d_out_exact.p);
        part_a2_exp(q);
        part_b_parity(q, d_Q.p, d_K.p, d_V.p, d_out_ref.p, d_out_exact.p);
        if (bench) part_c_bench(q, rounds);
    } catch (const std::exception& e) {
        std::printf("FAIL exception: %s\n", e.what());
        ++failures;
    }
    std::printf("GPU_MUSE_2M %s checks=%d failures=%d\n", failures ? "FAIL" : "PASS", checks, failures);
    std::fflush(stdout);
    return failures ? 1 : 0;
}
