// Wave-2AV Track B scaffold: decoupled GPU microbenchmark & verifier for Q8_0 GQA16 K-thread-split M=2..16 decode/verify.
// Includes only muse_glimmer_gqa16_decode.hpp and launches kernels directly on an in-order SYCL GPU queue. No environment
// variables are read by this harness (nor by any helper it calls: only gqa16_xmx_q8_prepare, EsimdGqa16SplitKQ8Roles and
// GqaSplitKMergeKernel<128>, which are environment-free).
//
// Muse global dims: hd=128, hq=32, hkv=2 -> 16 query heads per KV head (kXmxRatio = 16). scale = 1/sqrt(128).
// Exact Q8_0 KV layout (as in GqaXmxQ8Args / EsimdGqa16M1S8Kernel / EsimdGqa16SplitKQ8Roles):
//   K, V      int8_t  [position, n_kv_heads=2, 128]     (row pitch 256 B, kvh offset kvh*128, LSC pitch 2*128-1 = 255)
//   Ksc, Vsc  half    [position, n_kv_heads=2, 4]       (4 FP16 scales per 128 dims: one Q8_0 block per 32 elements;
//                                                     row pitch 16 B, kvh offset kvh*4 halves = kvh*8 B)
//   Dequant   value(pos, kvh, d) = half(x) * scale in FP16 for scale < 512 (half bits 0x7fff < 0x6000), else float(x)*float(scale)
//   Q, out    float   [M, n_heads=32, 128]              (row pitch 32*128 floats, 64-byte aligned base)
//   Linear causal geometry via gqa16_xmx_q8_prepare<false>(..., M, kv_pos = pos0, ..., swa_window = 0, meta = nullptr):
//   row m sits at position pos0 + m and attends keys 0 .. min(pos0 + m, S - 1). KV rows > last_key (= pos0 + M - 1) are
//   NaN/Inf scale-poisoned to prove causal/blind-key exclusion.
//
// Baseline arm: shipped Roles kernel EsimdGqa16SplitKQ8Roles<false> (with Roles::fit_splits) + GqaSplitKMergeKernel<128>,
// using our own 0x7e-guarded scratch instead of the global scratch pool. Candidate arm:
//   default (#else, neither hook macro active): runs the shipped Roles baseline itself (clean standalone run, speedup ~1).
//   -DB70_2AV_GQA16_WIRED: calls the Track B external hook below (declared at global scope; may also be supplied by a header
//   named by -DB70_2AV_GQA16_M16_HOOK_HEADER='"path.hpp"', or symbol renamed via -DB70_2AV_GQA16_M16_HOOK_FN=name):
//     bool b70_2av_launch_gqa16_m16_split(
//         sycl::queue& q, b70::muse::GqaXmxQ8Args a, float* out,
//         float* scratch_o, float* scratch_ms, size_t scratch_floats);
//   Hook contract:
//     - `a` is prepared by gqa16_xmx_q8_prepare<false> (a.splits pre-set, <= 64 for our shapes; scratch sized for
//       M*n_heads*64*128 and M*n_heads*64*2 floats respectively). The hook may adjust a.splits (keep
//       size_t(M)*a.n_heads*a.splits*128 <= scratch_floats and *2 for ms) and writes partials in Roles layout
//       (part_o [m][h][s][128], part_ms [m][h][s][2]) if it wants the caller to merge — OR does its own merge.
//     - Regardless, the hook must write the FINAL FP32 output [M, 32, 128] into `out` itself (running merge or direct),
//       on the in-order queue `q`, asynchronously (no q.wait() needed).
//     - Returns true if it submitted work; returns false to refuse this shape (harness then runs Roles baseline into `out`).
//       For M = 2..16 wired builds are checked to accept (hook_ran == true); M = 1 may refuse OR run with oracle parity.
//   -DB70_2AV_TEST_GQA16_M16 alone compiles the hook-test label/guards in baseline fallback (no link dependency); combine
//   with -DB70_2AV_GQA16_WIRED to actually wire Track B's kernel.
//
// Every GPU buffer sits between 256-byte 0x7e front and back guards (payload 64-byte aligned) and every guard is checked.
// Cold bench flushes L2 with a 128 MiB high-entropy PRNG device-to-device copy and uses mirrored {base, cand, cand, base}
// warmups and timed reps. Zero environment-variable reads.
//
// Canonical AOT build (from /home/steve/llm-optimizations):
//   icpx -fsycl -O2 -std=c++20 -Wall -Wextra -Wno-unknown-pragmas -fp-model=precise -ffp-contract=off \
//     -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option -fsycl-targets=intel_gpu_bmg_g31 \
//     -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders \
//     -Iarcane/include/kernels/dpas -Iarcane/include/kernels/moe -Iarcane/include/kernels/attention \
//     -Iarcane/include/kernels/ssm -Iarcane/include/kernels/norm_hc -Iarcane/include/kernels/quant \
//     -Iarcane/include/kernels/sampling -Iarcane/src \
//     arcane/tests/test_muse_2av_gqa16_m16_split_gpu.cpp -o /tmp/test_muse_2av_gqa16_m16_split_gpu
// Wired Track B build adds: -DB70_2AV_TEST_GQA16_M16 -DB70_2AV_GQA16_WIRED (plus Track B's hook definition TU/header).
//
// Modes / CLI (unknown or conflicting flags exit 2; runtime/check failures exit 1; all pass and checks>0 exit 0):
//   (default)      correctness verification + cold/warm benchmark
//   --verify-only  correctness verification only
//   --bench-only   cold/warm benchmark only (still checks guards, finite outputs, no untouched 0x7e words, timings > 0)
//   --reps N       mirrored rounds per bench arm (1..10000, default 8; default 2 with --quick)
//   --quick        lighter oracle row sample on S=131072 and default --reps 2 (all shapes still covered)

#define B70_MUSE_KQ_NO_EXACT 1
#include "../src/models/muse_glimmer_gqa16_decode.hpp"

#include <cstdio>

#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
int main() {
    std::printf("GPU_MUSE_2AV_GQA16_M16 SKIPPED (B70_SHARED_HOST_ONLY or B70_XE_LPG)\n");
    return 0;
}
#else

#include <sycl/sycl.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

namespace mu = b70::muse;
using half = sycl::half;

#ifdef B70_2AV_GQA16_M16_HOOK_HEADER
#include B70_2AV_GQA16_M16_HOOK_HEADER
#endif

#ifndef B70_2AV_GQA16_M16_HOOK_FN
#define B70_2AV_GQA16_M16_HOOK_FN b70_2av_launch_gqa16_m16_split
#endif

// External Track B hook entry point (only referenced when B70_2AV_GQA16_WIRED is defined).
bool B70_2AV_GQA16_M16_HOOK_FN(sycl::queue& q, mu::GqaXmxQ8Args a, float* out, float* scratch_o, float* scratch_ms,
                               size_t scratch_floats);

namespace {

constexpr int kHd = 128, kHq = 32, kHkv = 2, kXmx = 16;
constexpr int kQ8Block = 32, kScPerHead = kHd / kQ8Block;   // 4 Q8_0 blocks of 32 values per KV head row
constexpr int kBenchMs[3] = {2, 8, 16};
constexpr int kBenchSs[3] = {16384, 131072, 262144};
constexpr int kMaxBenchS = 262144;
constexpr int kScratchMaxSplits = 64;
constexpr size_t kScratchOFloats = size_t(16) * kHq * kScratchMaxSplits * kHd;   // covers M<=16, splits<=64
constexpr size_t kScratchMsFloats = size_t(16) * kHq * kScratchMaxSplits * 2;
constexpr float kScale = 0.08838834764831845f;              // 1 / sqrt(128)
constexpr double kRelL2Cap = 3.0e-3;                        // FP32 oracle relL2 gate (2x used 2e-3 on Roles)
constexpr double kCandVsBaseCap = 1.0e-2;                   // cross-check gate candidate vs Roles baseline
constexpr uint8_t kFillByte = 0x7e;
constexpr uint32_t kFillWord = 0x7e7e7e7eu;
constexpr size_t kGuardBytes = 256;                         // 256 B front+back guards; payload stays 64 B aligned
constexpr size_t kMiB = size_t(1) << 20;
constexpr size_t kFlushBytes = size_t(128) * kMiB;

static_assert(kHq == kHkv * kXmx && kXmx == mu::kXmxRatio);
static_assert(kScPerHead == 4 && kHd % kQ8Block == 0);
static_assert(kGuardBytes % 64 == 0);

uint64_t checks = 0, failures = 0;
size_t hook_submits = 0, hook_refusals = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok && ++failures <= 80) std::printf("FAIL %s\n", what.c_str());
}

uint64_t mix64(uint64_t v) {
    v += 0x9e3779b97f4a7c15ull;
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
    return v ^ (v >> 31);
}

float uniform_signed(uint64_t s) {
    const uint32_t u = uint32_t(mix64(s) >> 40);            // 24 random bits
    return float(u) * (1.0f / 8388608.0f) - 1.0f;           // [-1, 1)
}

template <class F>
void parallel(size_t n, F f) {
    if (!n) return;
    const size_t nt = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 32);
    std::vector<std::thread> pool;
    pool.reserve(nt);
    for (size_t t = 0; t < nt; ++t) pool.emplace_back([=] { for (size_t i = n * t / nt; i < n * (t + 1) / nt; ++i) f(i); });
    for (auto& th : pool) th.join();
}

double median(std::vector<double> v) {
    if (v.empty()) return 0.0;
    std::sort(v.begin(), v.end());
    return (v.size() & 1) ? v[v.size() / 2] : 0.5 * (v[v.size() / 2 - 1] + v[v.size() / 2]);
}

// ------------------------------- strict CLI (zero environment reads) ---------------------------------------

struct CliError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Cli {
    bool do_verify = true, do_bench = true, quick = false;
    bool verify_seen = false, bench_seen = false, reps_seen = false, quick_seen = false;
    int reps = 8;
};

long parse_long_strict(const std::string& s, long lo, long hi, const char* what) {
    if (s.empty()) throw CliError(std::string("empty value for ") + what);
    for (char c : s)
        if (c < '0' || c > '9') throw CliError(std::string("non-digit in value for ") + what + ": " + s);
    long v = 0;
    const auto r = std::from_chars(s.data(), s.data() + s.size(), v, 10);
    if (r.ec != std::errc() || r.ptr != s.data() + s.size() || v < lo || v > hi)
        throw CliError(std::string("out-of-range value for ") + what + ": " + s);
    return v;
}

Cli parse_cli(int argc, char** argv) {
    Cli c;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--verify-only") {
            if (c.verify_seen) throw CliError("duplicate --verify-only");
            c.verify_seen = true;
            c.do_verify = true;
            c.do_bench = false;
        } else if (a == "--bench-only") {
            if (c.bench_seen) throw CliError("duplicate --bench-only");
            c.bench_seen = true;
            c.do_bench = true;
            c.do_verify = false;
        } else if (a == "--reps") {
            if (c.reps_seen) throw CliError("duplicate --reps");
            if (i + 1 >= argc) throw CliError("--reps requires a value");
            c.reps = int(parse_long_strict(argv[++i], 1, 10000, "--reps"));
            c.reps_seen = true;
        } else if (a == "--quick") {
            if (c.quick_seen) throw CliError("duplicate --quick");
            c.quick_seen = true;
            c.quick = true;
        } else {
            throw CliError("unknown or unexpected argument: " + a);
        }
    }
    if (c.verify_seen && c.bench_seen) throw CliError("conflicting flags: --verify-only and --bench-only");
    if (!c.reps_seen && c.quick) c.reps = 2;
    return c;
}

void print_usage(FILE* f, const char* argv0) {
    std::fprintf(f,
                 "Usage: %s [--verify-only | --bench-only] [--reps N] [--quick]\n"
                 "  --verify-only  run verification only\n"
                 "  --bench-only   run benchmark only\n"
                 "  --reps N       mirrored bench rounds (1..10000, default 8, or 2 with --quick)\n"
                 "  --quick        smaller S=131072 oracle row sample and default reps=2\n",
                 argv0);
}

// ------------------------------- 0x7e-guarded device buffers ------------------------------------------------

template <class T>
struct GuardedBuf {
    sycl::queue& q;
    uint8_t* raw = nullptr;
    T* p = nullptr;
    size_t n = 0;

    GuardedBuf(sycl::queue& q_, size_t n_) : q(q_), n(n_) {
        raw = sycl::aligned_alloc_device<uint8_t>(64, total_bytes(), q);
        if (!raw) throw std::runtime_error("guarded device allocation failed");
        p = reinterpret_cast<T*>(raw + kGuardBytes);
        fill_poison();
    }
    GuardedBuf(const GuardedBuf&) = delete;
    GuardedBuf& operator=(const GuardedBuf&) = delete;
    ~GuardedBuf() {
        try { q.wait(); } catch (...) {}
        sycl::free(raw, q);
    }
    size_t payload_bytes() const { return n * sizeof(T); }
    size_t total_bytes() const { return kGuardBytes + payload_bytes() + kGuardBytes; }
    void fill_poison() { q.memset(raw, int(kFillByte), total_bytes()).wait_and_throw(); }
    void put(const void* src, size_t bytes) {
        if (bytes) {
            if (bytes > payload_bytes()) throw std::logic_error("GuardedBuf::put overflow");
            q.memcpy(p, src, bytes).wait_and_throw();
        }
    }
    void put_vec(const std::vector<T>& v) {
        if (v.size() > n) throw std::logic_error("GuardedBuf::put_vec overflow");
        put(v.data(), v.size() * sizeof(T));
    }
    void check_guards(const std::string& label) const {
        uint8_t head[kGuardBytes], tail[kGuardBytes];
        q.memcpy(head, raw, kGuardBytes).wait_and_throw();
        q.memcpy(tail, raw + kGuardBytes + payload_bytes(), kGuardBytes).wait_and_throw();
        bool ok = true;
        for (size_t i = 0; i < kGuardBytes; ++i) ok = ok && head[i] == kFillByte && tail[i] == kFillByte;
        check(ok, label + " front+back 0x7e guards untouched");
    }
    std::vector<T> read_verified(const std::string& label) const {
        std::vector<uint8_t> b(total_bytes());
        q.memcpy(b.data(), raw, b.size()).wait_and_throw();
        bool lead_ok = true, tail_ok = true, any_written = false;
        for (size_t i = 0; i < kGuardBytes; ++i) {
            if (b[i] != kFillByte) lead_ok = false;
            if (b[kGuardBytes + payload_bytes() + i] != kFillByte) tail_ok = false;
        }
        for (size_t i = 0; i < payload_bytes(); ++i)
            if (b[kGuardBytes + i] != kFillByte) { any_written = true; break; }
        check(lead_ok, label + " leading 0x7e byte guard untouched");
        check(tail_ok, label + " trailing 0x7e byte guard untouched");
        check(any_written, label + " active slice written (not all 0x7e)");
        std::vector<T> out(n);
        if (payload_bytes()) std::memcpy(out.data(), b.data() + kGuardBytes, payload_bytes());
        return out;
    }
};

struct L2Flush {
    sycl::queue& q;
    GuardedBuf<uint8_t> src, dst;
    explicit L2Flush(sycl::queue& q_)
        : q(q_), src(q_, kFlushBytes), dst(q_, kFlushBytes) {
        std::vector<uint64_t> w(kFlushBytes / sizeof(uint64_t));
        parallel(w.size(), [&](size_t i) { w[i] = mix64(uint64_t(i) * 0x9e3779b97f4a7c15ull ^ 0x2a17c5d3e94b8f01ull); });
        src.put(w.data(), kFlushBytes);
        std::fill(w.begin(), w.end(), 0);
        parallel(w.size(), [&](size_t i) { w[i] = mix64(uint64_t(i) * 0xd6e8feb86659fd93ull ^ 0x517cc1b727220a95ull); });
        dst.put(w.data(), kFlushBytes);
    }
    void cold() { q.memcpy(dst.p, src.p, kFlushBytes).wait_and_throw(); }
};

// ------------------------------- host Q8_0 KV, dequantization and FP32 CPU oracle ---------------------------

float dequant_code(int8_t x, half s) {
    const uint16_t bits = sycl::bit_cast<uint16_t>(s);
    if ((bits & 0x7fffu) < 0x6000u) return float(half(half(float(int(x))) * s));
    return float(s) * float(int(x));
}

enum class Pattern { Finite, SubnormalZeroScale, ZeroK, ZeroV, Outlier };

struct HostQ8Kv {
    int S = 0, alloc_rows = 0;
    std::vector<int8_t> k, v;     // [alloc_rows, 2, 128]
    std::vector<half> ks, vs;     // [alloc_rows, 2, 4]
    std::vector<float> kd, vd;    // dequantized visible cache [S, 2, 128] for the CPU oracle
};

HostQ8Kv make_q8_kv(int S, int pos0, int M, Pattern pat, uint64_t seed) {
    HostQ8Kv h;
    h.S = S;
    h.alloc_rows = S + 64;      // slack rows beyond S (always >= pos0 + M) so tail surfaces never touch unallocated memory
    const size_t kc_n = size_t(h.alloc_rows) * kHkv * kHd;
    const size_t sc_n = size_t(h.alloc_rows) * kHkv * kScPerHead;
    h.k.resize(kc_n);
    h.v.resize(kc_n);
    h.ks.resize(sc_n);
    h.vs.resize(sc_n);

    parallel(size_t(h.alloc_rows) * kHkv, [&](size_t kh) {
        const uint64_t s0 = seed ^ (uint64_t(kh) * 0x9e3779b97f4a7c15ull);
        for (int b = 0; b < kScPerHead; ++b) {
            const size_t bi = kh * kScPerHead + size_t(b);
            const float u1 = uniform_signed(s0 + bi * 1315423911ull + 1u);
            const float u2 = uniform_signed(s0 + bi * 2654435761ull + 2u);
            const uint64_t sel = mix64(s0 ^ (bi * 0x517cc1b727220a95ull));
            float sk = 0.015f + 0.02f * (u1 * 0.5f + 0.5f);
            float sv = 0.015f + 0.02f * (u2 * 0.5f + 0.5f);
            half hsk = half(sk), hsv = half(sv);
            bool big_k = false, big_v = false;
            if (pat == Pattern::SubnormalZeroScale) {
                if ((sel & 7u) == 0u) hsk = sycl::bit_cast<half>(uint16_t(1u + ((sel >> 6) % 1023u)));   // FP16 subnormals
                if (((sel >> 3) & 7u) == 0u) hsv = sycl::bit_cast<half>(uint16_t(1u + ((sel >> 18) % 1023u)));
                if ((sel >> 30) % 16u == 0u) hsk = half(0.0f);                                          // zero scales
                if ((sel >> 34) % 16u == 0u) hsv = half(0.0f);
            } else if (pat == Pattern::Outlier) {
                // Wide dynamic-range scales (2^-4 .. 2^3 plus a 1/32 share at 512.0 exercising the >=512 FP32 branch),
                // paired with bounded codes on the 512-scale blocks so half tiles and products stay well inside range.
                sk = std::exp2(float(int((sel >> 8) % 8u) - 4));
                sv = std::exp2(float(int((sel >> 16) % 8u) - 4));
                big_k = (sel >> 24) % 32u == 0u;
                big_v = (sel >> 29) % 32u == 0u;
                if (big_k) hsk = half(512.0f); else hsk = half(sk);
                if (big_v) hsv = half(512.0f); else hsv = half(sv);
            }
            h.ks[bi] = hsk;
            h.vs[bi] = hsv;
            for (int i = 0; i < kQ8Block; ++i) {
                const size_t d = size_t(b) * kQ8Block + size_t(i);
                const size_t idx = kh * kHd + d;
                int ck = int(uniform_signed(s0 + idx * 17ull + 3u) * 126.0f);
                int cv = int(uniform_signed(s0 + idx * 31ull + 7u) * 126.0f);
                if (big_k) ck = int(uniform_signed(s0 + idx * 41ull + 9u) * 2.9f);
                if (big_v) cv = int(uniform_signed(s0 + idx * 43ull + 11u) * 2.9f);
                h.k[idx] = int8_t(std::clamp(ck, -128, 127));
                h.v[idx] = int8_t(std::clamp(cv, -128, 127));
            }
        }
    });
    if (pat == Pattern::ZeroK) std::fill(h.k.begin(), h.k.end(), int8_t(0));
    if (pat == Pattern::ZeroV) std::fill(h.v.begin(), h.v.end(), int8_t(0));

    // Keys strictly above last_key (= pos0 + M - 1) are blind for every row: poison their scales with NaN/+-Inf
    // and codes with alternating extremes. Correct masking must ignore them completely.
    const size_t p0 = size_t(pos0 + M) * kHkv * kScPerHead;
    const size_t p1 = std::min(h.ks.size(), p0 + size_t(32 * kHkv * kScPerHead));
    const half pats[3] = {std::numeric_limits<half>::quiet_NaN(), std::numeric_limits<half>::infinity(),
                          -std::numeric_limits<half>::infinity()};
    for (size_t i = p0; i < p1; ++i) {
        const half pat_s = pats[(i - p0) % 3];
        h.ks[i] = pat_s;
        h.vs[i] = pats[(i - p0 + 1) % 3];
    }
    const size_t r0 = size_t(pos0 + M) * kHkv * kHd;
    const size_t r1 = std::min(h.k.size(), r0 + size_t(32 * kHkv * kHd));
    for (size_t i = r0; i < r1; ++i) {
        h.k[i] = int8_t((i & 1) ? -128 : 127);
        h.v[i] = int8_t((i & 1) ? 127 : -128);
    }

    // Pre-dequantize the visible cache [0, S) once so the oracle inner loop is pure FP32 loads.
    h.kd.resize(size_t(S) * kHkv * kHd);
    h.vd.resize(size_t(S) * kHkv * kHd);
    parallel(size_t(S), [&](size_t r) {
        for (int kvh = 0; kvh < kHkv; ++kvh) {
            const size_t src = (r * kHkv + size_t(kvh)) * kHd;
            const size_t dst = src;
            for (int b = 0; b < kScPerHead; ++b) {
                const size_t si = (r * kHkv + size_t(kvh)) * kScPerHead + size_t(b);
                for (int i = 0; i < kQ8Block; ++i) {
                    h.kd[dst + size_t(b) * kQ8Block + size_t(i)] = dequant_code(h.k[src + size_t(b) * kQ8Block + size_t(i)], h.ks[si]);
                    h.vd[dst + size_t(b) * kQ8Block + size_t(i)] = dequant_code(h.v[src + size_t(b) * kQ8Block + size_t(i)], h.vs[si]);
                }
            }
        }
    });
    return h;
}

std::vector<float> make_queries(int M, int pos0, Pattern pat, uint64_t seed) {
    std::vector<float> q(size_t(M) * kHq * kHd);
    parallel(q.size(), [&](size_t i) {
        float v = (pat == Pattern::Outlier ? 0.04f : 0.6f) *
                  uniform_signed(seed ^ (uint64_t(i) * 0x9e3779b97f4a7c15ull) ^ uint64_t(pos0) * 977ull);
        if (pat == Pattern::Outlier && (mix64(seed + i * 7919ull) & 63u) == 0u) v *= 6.0f;   // sparse Q outliers
        if (pat == Pattern::SubnormalZeroScale && i % 61u == 0u)
            v = std::numeric_limits<float>::denorm_min() * 100.0f;   // float subnormal Q elements
        q[i] = v;
    });
    return q;
}

std::vector<float> cpu_oracle(const HostQ8Kv& h, const std::vector<float>& Q, int M, int pos0,
                              const std::vector<int>& rows) {
    std::vector<float> ref(size_t(M) * kHq * kHd, 0.0f);
    const size_t njobs = rows.size() * size_t(kHq);
    const size_t max_len = size_t(pos0 + M) < size_t(h.S) ? size_t(pos0 + M) : size_t(h.S);
    const size_t nt = std::min(njobs, std::max<size_t>(1, std::min<size_t>(std::thread::hardware_concurrency(), 32)));
    std::vector<std::thread> pool;
    pool.reserve(nt);
    for (size_t t = 0; t < nt; ++t) {
        pool.emplace_back([=, &h, &Q, &rows, &ref] {
            std::vector<double> w(max_len), acc(kHd);
            for (size_t job = njobs * t / nt; job < njobs * (t + 1) / nt; ++job) {
                const int m = rows[job / kHq];
                const int head = int(job % kHq), kvh = head / kXmx;
                const int hi = std::min(pos0 + m, h.S - 1);
                const size_t len = size_t(hi + 1);
                const float* qp = Q.data() + (size_t(m) * kHq + size_t(head)) * kHd;
                double mx = -std::numeric_limits<double>::infinity();
                for (size_t j = 0; j < len; ++j) {
                    const float* kp = h.kd.data() + (j * kHkv + size_t(kvh)) * kHd;
                    double dot = 0.0;
                    for (int d = 0; d < kHd; ++d) dot += double(qp[d]) * double(kp[d]);
                    const double s = double(float(dot) * kScale);
                    w[j] = s;
                    if (s > mx) mx = s;
                }
                double sum = 0.0;
                for (size_t j = 0; j < len; ++j) {
                    const double e = std::exp(w[j] - mx);
                    w[j] = e;
                    sum += e;
                }
                std::fill(acc.begin(), acc.end(), 0.0);
                for (size_t j = 0; j < len; ++j) {
                    const float* vp = h.vd.data() + (j * kHkv + size_t(kvh)) * kHd;
                    const double wj = w[j];
                    for (int d = 0; d < kHd; ++d) acc[d] += wj * double(vp[d]);
                }
                float* op = ref.data() + (size_t(m) * kHq + size_t(head)) * kHd;
                for (int d = 0; d < kHd; ++d) op[d] = sum > 0.0 ? float(acc[d] / sum) : 0.0f;
            }
        });
    }
    for (auto& th : pool) th.join();
    return ref;
}

struct Cmp {
    double rel_l2 = 0.0, max_abs = 0.0;
    size_t nonfinite_full = 0, nonfinite_ref = 0, untouched_fill = 0, compared = 0;
};

Cmp scan_output(const std::vector<float>& got) {
    Cmp c;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) ++c.nonfinite_full;      // 0 NaN/Inf over the ENTIRE active slice
        uint32_t bits = 0;
        std::memcpy(&bits, &got[i], 4);
        if (bits == kFillWord) ++c.untouched_fill;
    }
    return c;
}

Cmp compare_rows(const std::vector<float>& got, const std::vector<float>& ref, const std::vector<int>& rows) {
    Cmp c = scan_output(got);
    double num = 0.0, den = 0.0;
    for (int m : rows) {
        for (int i = 0; i < kHq * kHd; ++i) {
            const size_t at = size_t(m) * kHq * kHd + size_t(i);
            const double g = double(got[at]), r = double(ref[at]);
            if (!std::isfinite(ref[at])) ++c.nonfinite_ref;
            ++c.compared;
            if (std::isfinite(g) && std::isfinite(r)) {
                const double e = g - r;
                num += e * e;
                den += r * r;
                c.max_abs = std::max(c.max_abs, std::fabs(e));
            } else {
                num += 1.0e30;
            }
        }
    }
    c.rel_l2 = den > 0.0 ? std::sqrt(num / den) : (std::sqrt(num) <= 1e-3 ? 0.0 : std::numeric_limits<double>::infinity());
    return c;
}

// ------------------------------- kernel launchers ------------------------------------------------------------

// Shipped Wave-2Z Roles baseline (M=1..16 linear Q8_0), no env reads, own guarded scratch.
void launch_roles(sycl::queue& q, mu::GqaXmxQ8Args a, float* out, float* scratch_o, float* scratch_ms) {
    using Roles = mu::EsimdGqa16SplitKQ8Roles<false>;
    a.splits = Roles::fit_splits(a);
    a.out = out;
    a.ms = nullptr;
    if (a.splits > 1) {
        a.out = scratch_o;
        a.ms = scratch_ms;
    }
    q.parallel_for(Roles::range(a), Roles{a});
    if (a.splits > 1) {
        q.parallel_for(sycl::nd_range<1>(size_t(a.M) * size_t(a.n_heads) * 16, size_t(b70::detail::kGqaSplitkNsg) * 16),
                       b70::detail::GqaSplitKMergeKernel<128>{a.out, a.ms, out, a.n_heads, a.splits});
    }
}

#ifdef B70_2AV_GQA16_WIRED
constexpr bool kWired = true;
#else
constexpr bool kWired = false;
#endif

#ifdef B70_2AV_TEST_GQA16_M16
constexpr bool kTestMacro = true;
#else
constexpr bool kTestMacro = false;
#endif

const char* hook_mode_name() {
    if (kWired && kTestMacro) return "wired(B70_2AV_TEST_GQA16_M16+B70_2AV_GQA16_WIRED)";
    if (kWired) return "wired(B70_2AV_GQA16_WIRED)";
    if (kTestMacro) return "unwired-fallback(B70_2AV_TEST_GQA16_M16)";
    return "roles-baseline-default";
}

// Candidate arm: Track B hook when wired, shipped Roles baseline in default #else (and on hook refusal).
// hook_ran reports whether Track B's own hook submitted work (false = fallback Roles or default build).
bool run_candidate(sycl::queue& q, mu::GqaXmxQ8Args a, float* out, float* scratch_o, float* scratch_ms, bool* hook_ran) {
    *hook_ran = false;
#ifdef B70_2AV_GQA16_WIRED
    if (B70_2AV_GQA16_M16_HOOK_FN(q, a, out, scratch_o, scratch_ms, kScratchOFloats)) {
        *hook_ran = true;
        ++hook_submits;
        return true;
    }
    ++hook_refusals;
#endif
    launch_roles(q, a, out, scratch_o, scratch_ms);
    return true;
}

// Host-side refusal checks of gqa16_xmx_q8_prepare<false> (pure host geometry checks, zero env reads).
void check_refusals(sycl::queue& q, const mu::GqaQ8Cache& cache, const float* dq, const float* dout) {
    const auto prep = [&](int M, int kv_pos, int n_heads, int n_kv_heads, int hd, int swa) {
        mu::GqaXmxQ8Args t{};
        return mu::gqa16_xmx_q8_prepare<false>(t, dq, cache, dout, M, kv_pos, n_heads, n_kv_heads, hd, kScale, swa,
                                               static_cast<const mu::TreeDeviceMeta*>(nullptr), 0);
    };
    check(!prep(0, 16, kHq, kHkv, kHd, 0), "prepare refuses M=0 for WIDE=false");
    check(!prep(17, 16, kHq, kHkv, kHd, 0), "prepare refuses M=17 for WIDE=false (M=16 max)");
    check(!prep(4, -1, kHq, kHkv, kHd, 0), "prepare refuses kv_pos=-1");
    check(!prep(4, 16, kHq, kHkv, kHd, -1), "prepare refuses swa_window=-1");
    check(!prep(4, 16, 16, kHkv, kHd, 0), "prepare refuses n_heads=16 with n_kv_heads=2 (not 16:1 GQA)");
    check(!prep(4, 16, kHq, kHkv, 64, 0), "prepare refuses head_dim=64 (requires hd=128)");
}

std::vector<int> sampled_rows(int M, bool quick) {
    if (quick) {
        std::vector<int> r = {0, M / 2, M - 1};
        std::sort(r.begin(), r.end());
        r.erase(std::unique(r.begin(), r.end()), r.end());
        return r;
    }
    std::vector<int> r = {0, 1, M / 3, M / 2, (2 * M) / 3, M - 2, M - 1};
    std::sort(r.begin(), r.end());
    r.erase(std::unique(r.begin(), r.end()), r.end());
    return r;
}

struct VerifyCase {
    const char* name;
    int M, S, pos0;
    Pattern pat;
    bool sample_rows;
};

bool verify_one(sycl::queue& q, const VerifyCase& c, bool quick) {
    const bool inv_ok = c.pos0 >= 0 && c.M >= 1 && c.M <= 16 && c.pos0 + c.M <= c.S;
    check(inv_ok, std::string("valid pos0+M<=S ") + c.name);
    if (!inv_ok) return false;

    const uint64_t seed = 0x2a7c5b3d9f1e37ull ^ (uint64_t(c.S) * 1315423911ull) ^ (uint64_t(c.M) * 2654435761ull) ^
                          (uint64_t(c.pos0 + int(c.pat) * 4096));
    const HostQ8Kv h = make_q8_kv(c.S, c.pos0, c.M, c.pat, seed);
    const std::vector<float> qv = make_queries(c.M, c.pos0, c.pat, seed ^ 0x5bd1e995ull);
    const size_t out_n = size_t(c.M) * kHq * kHd;

    GuardedBuf<int8_t> dk(q, size_t(h.alloc_rows) * kHkv * kHd), dv(q, size_t(h.alloc_rows) * kHkv * kHd);
    GuardedBuf<half> dks(q, size_t(h.alloc_rows) * kHkv * kScPerHead), dvs(q, size_t(h.alloc_rows) * kHkv * kScPerHead);
    GuardedBuf<float> dq(q, out_n), dout_base(q, out_n), dout_cand(q, out_n);
    GuardedBuf<float> dpart_o(q, kScratchOFloats), dpart_ms(q, kScratchMsFloats);

    dk.put(h.k.data(), h.k.size() * sizeof(int8_t));
    dv.put(h.v.data(), h.v.size() * sizeof(int8_t));
    dks.put(h.ks.data(), h.ks.size() * sizeof(half));
    dvs.put(h.vs.data(), h.vs.size() * sizeof(half));
    dq.put(qv.data(), qv.size() * sizeof(float));

    mu::GqaQ8Cache cache{};
    cache.k = dk.p;
    cache.k_sc = dks.p;
    cache.v = dv.p;
    cache.v_sc = dvs.p;

    mu::GqaXmxQ8Args a{};
    const bool ok_prep = mu::gqa16_xmx_q8_prepare<false>(
        a, dq.p, cache, dout_base.p, c.M, c.pos0, kHq, kHkv, kHd, kScale, 0,
        static_cast<const mu::TreeDeviceMeta*>(nullptr), 0);
    check(ok_prep, std::string(c.name) + " gqa16_xmx_q8_prepare<false> accepted");
    if (!ok_prep) return false;

    dout_base.fill_poison();
    dout_cand.fill_poison();
    launch_roles(q, a, dout_base.p, dpart_o.p, dpart_ms.p);
    bool hook_ran = false;
    run_candidate(q, a, dout_cand.p, dpart_o.p, dpart_ms.p, &hook_ran);
    q.wait_and_throw();

    dk.check_guards(std::string(c.name) + " K");
    dv.check_guards(std::string(c.name) + " V");
    dks.check_guards(std::string(c.name) + " Ksc");
    dvs.check_guards(std::string(c.name) + " Vsc");
    dq.check_guards(std::string(c.name) + " Q");
    dpart_o.check_guards(std::string(c.name) + " part_o");
    dpart_ms.check_guards(std::string(c.name) + " part_ms");

    const std::vector<float> got_base = dout_base.read_verified(std::string(c.name) + " base out");
    const std::vector<float> got_cand = dout_cand.read_verified(std::string(c.name) + " cand out");

    std::vector<int> rows(size_t(c.M));
    std::iota(rows.begin(), rows.end(), 0);
    if (c.sample_rows) rows = sampled_rows(c.M, quick);

    const std::vector<float> ref = cpu_oracle(h, qv, c.M, c.pos0, rows);
    const Cmp cb = compare_rows(got_base, ref, rows);
    const Cmp cc = compare_rows(got_cand, ref, rows);

    check(cb.nonfinite_full == 0 && cc.nonfinite_full == 0, std::string(c.name) + " 0 NaN/Inf in full outputs");
    check(cb.untouched_fill == 0 && cc.untouched_fill == 0, std::string(c.name) + " no untouched 0x7e7e7e7e words");
    check(cb.nonfinite_ref == 0 && cc.nonfinite_ref == 0, std::string(c.name) + " oracle reference finite");
    check(cb.compared == rows.size() * size_t(kHq * kHd), std::string(c.name) + " compared expected element count");
    check(cb.rel_l2 <= kRelL2Cap, std::string(c.name) + " baseline Roles vs CPU oracle relL2=" + std::to_string(cb.rel_l2));
    check(cc.rel_l2 <= kRelL2Cap, std::string(c.name) + " candidate vs CPU oracle relL2=" + std::to_string(cc.rel_l2));

    std::vector<int> all_rows(size_t(c.M));
    std::iota(all_rows.begin(), all_rows.end(), 0);
    const Cmp cvb = compare_rows(got_cand, got_base, all_rows);
    check(cvb.nonfinite_full == 0 && cvb.rel_l2 <= kCandVsBaseCap,
          std::string(c.name) + " candidate vs Roles baseline relL2=" + std::to_string(cvb.rel_l2));

    if (kWired && c.M >= 2) check(hook_ran, std::string(c.name) + " wired hook accepted M>=2 shape");
    if (c.M == 1) {
        // M=1 contract: refused (falls back to Roles, which matched oracle above) OR exact oracle parity.
        check(hook_ran ? (cc.rel_l2 <= kRelL2Cap) : (cb.rel_l2 <= kRelL2Cap),
              std::string(c.name) + " M=1 refused-or-exact-parity contract");
    }

    std::printf("VERIFY %-30s M=%2d S=%6d pos0=%6d rows=%2d hook_ran=%d base_relL2=%.6f cand_relL2=%.6f cand_vs_base=%.6f "
                "max_abs=%.3e nan_inf=%zu checks_so_far=%llu\n",
                c.name, c.M, c.S, c.pos0, int(rows.size()), hook_ran ? 1 : 0, cb.rel_l2, cc.rel_l2, cvb.rel_l2,
                std::max(cb.max_abs, cc.max_abs), cb.nonfinite_full + cc.nonfinite_full,
                (unsigned long long)checks);
    std::fflush(stdout);
    return cc.rel_l2 <= kRelL2Cap;
}

void run_verify(sycl::queue& q, bool quick) {
    std::printf("== verify: Q8_0 GQA16 M=1..16 vs CPU FP32 oracle (hook_mode=%s) ==\n", hook_mode_name());
    const std::vector<VerifyCase> cases = {
        {"M2_S1024_pos1022", 2, 1024, 1022, Pattern::Finite, false},
        {"M8_S1024_pos0_dense_causal", 8, 1024, 0, Pattern::Finite, false},
        {"M16_S1024_pos1008", 16, 1024, 1008, Pattern::Finite, false},
        {"M16_S4096_pos4080", 16, 4096, 4080, Pattern::Finite, false},
        {"M15_S16384_pos16369_odd", 15, 16384, 16369, Pattern::Finite, false},
        {"M16_S131072_sampled", 16, 131072, 131056, Pattern::Finite, true},
        {"M1_S1024_pos1023", 1, 1024, 1023, Pattern::Finite, false},
        {"M1_S1024_pos0_dense", 1, 1024, 0, Pattern::Finite, false},
        {"M16_S16_pos0_tiny_hist", 16, 16, 0, Pattern::Finite, false},
        {"M16_S1024_subnormal_zero_sc", 16, 1024, 1008, Pattern::SubnormalZeroScale, false},
        {"M8_S1024_pos0_zeroK", 8, 1024, 0, Pattern::ZeroK, false},
        {"M8_S1024_pos0_zeroV", 8, 1024, 0, Pattern::ZeroV, false},
        {"M2_S1024_pos1022_outlier", 2, 1024, 1022, Pattern::Outlier, false},
    };
    for (const auto& c : cases) verify_one(q, c, quick);
    std::fflush(stdout);
}

// ------------------------------- benchmark -------------------------------------------------------------------

void run_bench(sycl::queue& q, int reps, L2Flush& flush) {
    std::printf("== bench: mirrored {base,cand,cand,base} vs shipped Roles, 128 MiB PRNG L2 flush (hook_mode=%s, reps=%d) ==\n",
                hook_mode_name(), reps);
    const uint64_t seed = 0x123456789abcdef0ull;
    // One shared KV device set at S_max = 262144; every cell uses prefix rows 0..S-1 with kv_pos = S - M.
    GuardedBuf<int8_t> dk(q, size_t(kMaxBenchS) * kHkv * kHd), dv(q, size_t(kMaxBenchS) * kHkv * kHd);
    GuardedBuf<half> dks(q, size_t(kMaxBenchS) * kHkv * kScPerHead), dvs(q, size_t(kMaxBenchS) * kHkv * kScPerHead);
    {
        std::vector<int8_t> hk(size_t(kMaxBenchS) * kHkv * kHd), hv(hk.size());
        std::vector<half> hks(size_t(kMaxBenchS) * kHkv * kScPerHead), hvs(hks.size());
        parallel(hk.size(), [&](size_t i) {
            hk[i] = int8_t(int(uniform_signed(seed + i * 17ull) * 120.0f));
            hv[i] = int8_t(int(uniform_signed(seed ^ 0x9e3779b9ull + i * 31ull) * 120.0f));
        });
        parallel(hks.size(), [&](size_t i) {
            hks[i] = half(0.015f + 0.02f * (uniform_signed(seed + i * 13ull) * 0.5f + 0.5f));
            hvs[i] = half(0.015f + 0.02f * (uniform_signed(seed + i * 29ull) * 0.5f + 0.5f));
        });
        dk.put(hk.data(), hk.size()); dv.put(hv.data(), hv.size());
        dks.put(hks.data(), hks.size() * sizeof(half)); dvs.put(hvs.data(), hvs.size() * sizeof(half));
    }

    mu::GqaQ8Cache cache{};
    cache.k = dk.p; cache.k_sc = dks.p; cache.v = dv.p; cache.v_sc = dvs.p;

    GuardedBuf<float> dpart_o(q, kScratchOFloats), dpart_ms(q, kScratchMsFloats);

    for (int M : kBenchMs) {
        for (int S : kBenchSs) {
            const int pos0 = S - M;                              // last query row lands on S-1, full history length S
            const size_t out_n = size_t(M) * kHq * kHd;
            GuardedBuf<float> dq(q, out_n), dout_base(q, out_n), dout_cand(q, out_n);
            const std::vector<float> qv = make_queries(M, pos0, Pattern::Finite, seed ^ uint64_t(S));
            dq.put(qv.data(), qv.size() * sizeof(float));

            mu::GqaXmxQ8Args a{};
            const bool ok_prep = mu::gqa16_xmx_q8_prepare<false>(
                a, dq.p, cache, dout_base.p, M, pos0, kHq, kHkv, kHd, kScale, 0,
                static_cast<const mu::TreeDeviceMeta*>(nullptr), 0);
            check(ok_prep, "bench gqa16_xmx_q8_prepare accepted");
            if (!ok_prep) continue;

            const auto run_base = [&] { launch_roles(q, a, dout_base.p, dpart_o.p, dpart_ms.p); };
            const auto run_cand = [&] {
                bool hr = false;
                run_candidate(q, a, dout_cand.p, dpart_o.p, dpart_ms.p, &hr);
            };
            // Mirrored {base, cand, cand, base} slots: 0=base, 1=cand, 2=cand, 3=base.
            const auto run_slot = [&](int slot) {
                if (slot == 0 || slot == 3) run_base(); else run_cand();
            };

            dout_base.fill_poison();
            dout_cand.fill_poison();
            // Mirrored warmups.
            for (int w = 0; w < 2; ++w)
                for (int slot = 0; slot < 4; ++slot) run_slot(slot);
            q.wait_and_throw();

            std::vector<double> cold[2], warm[2];
            for (int r = 0; r < reps; ++r) {
                for (int slot = 0; slot < 4; ++slot) {
                    flush.cold();
                    const auto t0 = std::chrono::steady_clock::now();
                    run_slot(slot);
                    q.wait_and_throw();
                    const auto t1 = std::chrono::steady_clock::now();
                    const int arm = (slot == 0 || slot == 3) ? 0 : 1;
                    cold[arm].push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                }
            }
            // Untimed warm pass in mirrored order, then timed mirrored warm reps (no L2 flush).
            for (int slot = 0; slot < 4; ++slot) run_slot(slot);
            q.wait_and_throw();
            for (int r = 0; r < reps; ++r) {
                for (int slot = 0; slot < 4; ++slot) {
                    const auto t0 = std::chrono::steady_clock::now();
                    run_slot(slot);
                    q.wait_and_throw();
                    const auto t1 = std::chrono::steady_clock::now();
                    const int arm = (slot == 0 || slot == 3) ? 0 : 1;
                    warm[arm].push_back(std::chrono::duration<double, std::micro>(t1 - t0).count());
                }
            }

            const double bc = median(cold[0]), cc = median(cold[1]);
            const double bw = median(warm[0]), cw = median(warm[1]);
            check(bc > 0.0 && cc > 0.0 && bw > 0.0 && cw > 0.0, "bench positive cold/warm timings");

            // Post-bench output guard/finite/no-untouched checks on both arms, plus a cheap cand-vs-base cross-check.
            dout_base.fill_poison();
            dout_cand.fill_poison();
            run_base();
            run_cand();
            q.wait_and_throw();
            const std::vector<float> ob = dout_base.read_verified("bench base out");
            const std::vector<float> oc = dout_cand.read_verified("bench cand out");
            Cmp sb = scan_output(ob);                                    // full-slice NaN / 0x7e scan only
            Cmp sc = scan_output(oc);
            check(sb.nonfinite_full == 0 && sc.nonfinite_full == 0, "bench outputs 0 NaN/Inf");
            check(sb.untouched_fill == 0 && sc.untouched_fill == 0, "bench outputs fully written (no 0x7e7e7e7e)");
            double xnum = 0.0, xden = 0.0;
            for (int m = 0; m < M; ++m)
                for (int i = 0; i < kHq * kHd; ++i) {
                    const size_t at = size_t(m) * kHq * kHd + size_t(i);
                    const double d = double(oc[at]) - double(ob[at]);
                    xnum += d * d;
                    xden += double(ob[at]) * double(ob[at]);
                }
            const double rel_x = xden > 0.0 ? std::sqrt(xnum / xden) : std::sqrt(xnum);
            check(rel_x <= kCandVsBaseCap, "bench cand vs base relL2 sanity");

            // Guards on every GPU buffer used by the bench.
            dk.check_guards("bench K");
            dv.check_guards("bench V");
            dks.check_guards("bench Ksc");
            dvs.check_guards("bench Vsc");
            dq.check_guards("bench Q");
            dpart_o.check_guards("bench part_o");
            dpart_ms.check_guards("bench part_ms");
            flush.src.check_guards("bench flush src");
            flush.dst.check_guards("bench flush dst");

            // Minimum useful device bytes per launch: K+V int8 codes, K+V FP16 scales, Q read and out write.
            const double kv_bytes = double(S) * (2.0 * kHkv * kHd * sizeof(int8_t) + 2.0 * kHkv * kScPerHead * sizeof(half));
            const double bytes = kv_bytes + 2.0 * double(M) * kHq * kHd * sizeof(float);
            const double base_cold_gbps = bytes / (bc * 1.0e3), cand_cold_gbps = bytes / (cc * 1.0e3);
            const double base_warm_gbps = bytes / (bw * 1.0e3), cand_warm_gbps = bytes / (cw * 1.0e3);

            std::printf("BENCH GQA16_M16 M=%d S=%d pos0=%d "
                        "base_cold_us=%.2f cold_us=%.2f base_warm_us=%.2f warm_us=%.2f "
                        "base_cold_GB/s=%.2f cold_GB/s=%.2f GB/s=%.2f base_warm_GB/s=%.2f warm_GB/s=%.2f "
                        "cold_speedup=%.4f warm_speedup=%.4f speedup=%.4f rel_vs_base=%.2e\n",
                        M, S, pos0, bc, cc, bw, cw, base_cold_gbps, cand_cold_gbps, cand_cold_gbps, base_warm_gbps,
                        cand_warm_gbps, bc / cc, bw / cw, bc / cc, rel_x);
            std::fflush(stdout);
        }
    }
}

} // namespace

int main(int argc, char** argv) {
    Cli cli;
    try {
        cli = parse_cli(argc, argv);
    } catch (const CliError& e) {
        std::fprintf(stderr, "CLI error: %s\n", e.what());
        print_usage(stderr, argv[0]);
        return 2;
    }

    try {
        sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order{}};
        std::printf("GPU_MUSE_2AV_GQA16_M16 device=%s in_order=%d hook_mode=%s\n",
                    q.get_device().get_info<sycl::info::device::name>().c_str(), q.is_in_order() ? 1 : 0, hook_mode_name());
        std::fflush(stdout);

        // Environment-free host refusal checks on tiny dummy allocations (guarded too).
        {
            GuardedBuf<int8_t> dk(q, 64 * kHkv * kHd), dv(q, 64 * kHkv * kHd);
            GuardedBuf<half> dks(q, 64 * kHkv * kScPerHead), dvs(q, 64 * kHkv * kScPerHead);
            GuardedBuf<float> dq(q, kHq * kHd), dout(q, kHq * kHd);
            mu::GqaQ8Cache cache{};
            cache.k = dk.p; cache.k_sc = dks.p; cache.v = dv.p; cache.v_sc = dvs.p;
            check_refusals(q, cache, dq.p, dout.p);
        }

        if (cli.do_verify) run_verify(q, cli.quick);
        if (cli.do_bench) {
            L2Flush flush(q);
            run_bench(q, cli.reps, flush);
        }

        const bool ok = failures == 0 && checks > 0;
        std::printf("GPU_MUSE_2AV_GQA16_M16 %s checks=%llu failures=%llu hook_submits=%zu hook_refusals=%zu\n",
                    ok ? "PASS" : "FAIL", (unsigned long long)checks, (unsigned long long)failures, hook_submits, hook_refusals);
        std::fflush(stdout);
        return ok ? 0 : 1;
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "SYCL exception: %s\n", e.what());
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Exception: %s\n", e.what());
        return 1;
    }
}

#endif
