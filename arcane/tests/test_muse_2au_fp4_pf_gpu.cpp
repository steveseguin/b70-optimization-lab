// Wave-2AU Track B: opt-in FP4-G32-F16 16K-key L2-resident slab dequant -> q8s8v2::tile prefill fast path.
// Decoupled from muse_glimmer_graph.hpp / umbrella headers: includes only xe2_dsv41_kv_fp4.hpp and
// muse_glimmer_fp4_kv.hpp, and submits EsimdFa2Attn128Fp4S8Kernel<Fp4ScaleFmt::F16> directly. It LAUNCHES one attention kernel by default and
// three with B70_2AU_TEST_SLAB + B70_2AU_SLAB_WIRED, but the image holds every kernel that the headers instantiate (830), so read .ze_info by name.
//
// Muse global prefill dims: hd=128, hq=32, hkv=2 (kXmxRatio=16), M=512, FP4 scale format F16 (18 B / 32 values:
// 64 B codes + 8 B FP16 scales per KV head per row; K/V code pitch 128 B, scale pitch 16 B per row for hkv=2).
//   baseline : EsimdFa2Attn128Fp4S8Kernel<Fp4ScaleFmt::F16> vs FP32 CPU attention oracle on the exact unpacked FP4
//              K/V (fp4::unpack_fp4_row_cpu), reporting relL2, max_abs and NaN/Inf counts.
//   slab hook: -DB70_2AU_TEST_SLAB enables the 16K slab L2 budget checks (16.625 MiB <= 24 MiB), slab buffer 0x7e
//              guards, and — once Track B Opus fills launch_deq_fp4_to_q8() / launch_fa2_fp4_slab() and defines
//              B70_2AU_SLAB_WIRED — exact int8 E2M1x2 unit equality, slab oracle checks and cold/warm speedups.
//
// All output slices sit between 256-byte 0x7e byte guards (64-byte aligned slice pointers); every guard is checked.
// Cold bench flushes L2 via a 128 MiB device-to-device PRNG copy (high entropy, no compressible constant pattern).
// Zero environment-variable reads.
//
// Canonical AOT build (from /home/steve/llm-optimizations):
//   icpx -fsycl -O2 -std=c++20 -Wall -Wextra -Wno-unknown-pragmas -fp-model=precise -ffp-contract=off \
//     -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option -fsycl-targets=intel_gpu_bmg_g31 \
//     -Iarcane/include -Iarcane/include/runtime -Iarcane/include/loaders \
//     -Iarcane/include/kernels/dpas -Iarcane/include/kernels/moe -Iarcane/include/kernels/attention \
//     -Iarcane/include/kernels/ssm -Iarcane/include/kernels/norm_hc -Iarcane/include/kernels/quant \
//     -Iarcane/include/kernels/sampling -Iarcane/src \
//     arcane/tests/test_muse_2au_fp4_pf_gpu.cpp -o /tmp/test_muse_2au_fp4_pf_gpu
// Track B slab build adds: -DB70_2AU_TEST_SLAB -DB70_2AU_SLAB_WIRED (the kernels are in muse_glimmer_fp4_kv.hpp).
//
// Modes / CLI (bad or conflicting flags exit 2; runtime/check failures exit 1; all pass and checks>0 exit 0):
//   (default)      correctness verification + cold/warm benchmark
//   --verify-only  correctness verification only
//   --bench-only   cold/warm benchmark only (still checks 0x7e guards, finite outputs, positive timings)
//   --rounds N     cold ABBA rounds per sequence length (1..1000, default 8)
//   --seq N        run the M=512 prefill sequence length S=N (512..1048576, multiple of 8) instead of {16384, 65536}
// Run: ZE_AFFINITY_MASK=0 /tmp/test_muse_2au_fp4_pf_gpu [--rounds 8 --seq 16384]

#define B70_MUSE_KQ_NO_EXACT 1

#include "xe2_dsv41_kv_fp4.hpp"
#include "../src/models/muse_glimmer_fp4_kv.hpp"

#include <cstdio>

#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
int main() {
    std::printf("GPU_MUSE_2AU_FP4_PF SKIPPED (B70_SHARED_HOST_ONLY or B70_XE_LPG)\n");
    return 0;
}
#else

#include <sycl/sycl.hpp>

#include <algorithm>
#include <charconv>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <vector>

#ifdef B70_2AU_SLAB_HEADER
#include B70_2AU_SLAB_HEADER
#endif

#ifndef B70_2AU_SLAB_NS
#define B70_2AU_SLAB_NS b70::muse::fp4kv
#endif

namespace fp4 = b70::muse::fp4kv;
namespace dsv = b70::dsv41_kv_fp4;

namespace {

constexpr int kHd = 128, kHq = 32, kHkv = 2, kXmx = 16;   // Muse global dims (kHq / kHkv == kXmx)
constexpr int kM = 512;                                    // prefill chunk rows benched
constexpr int kDefaultSeqs[2] = {16384, 65536};
constexpr int kSlabSeq = 16384;                            // 16K-key L2-resident slab
constexpr float kScale = 0.08838834764831845f;             // 1 / sqrt(128)
constexpr double kRelL2Gate = 0.03;                        // 2AO FA2 FP4 gate vs dequant oracle was 0.025

constexpr uint8_t kFillByte = 0x7e;
constexpr uint32_t kFillWord = 0x7e7e7e7eu;
constexpr size_t kGuardBytes = 256;                        // length 256 B, multiple of 64 -> aligned payload
constexpr size_t kMiB = size_t(1) << 20;
constexpr size_t kFlushBytes = size_t(128) * kMiB;         // 128 MiB PRNG L2 flush
constexpr size_t kL2Bytes = size_t(24) * kMiB;             // B70 L2
// 16K-key L2-resident slab budget: 16.625 MiB <= 24 MiB L2.
constexpr size_t kSlabL2BudgetBytes = size_t(16) * kMiB + (size_t(5) * kMiB) / 8;   // 0x10A0000 = 17,432,576 B
static_assert(kSlabL2BudgetBytes == 17432576u);
static_assert(kSlabL2BudgetBytes <= kL2Bytes, "16.625 MiB slab must fit in 24 MiB L2");
static_assert(kSlabSeq == kDefaultSeqs[0], "16K slab is S=16384");
static_assert(kHd == fp4::kHeadDim && kHq == kHkv * kXmx);
static_assert(fp4::EsimdFa2Attn128Fp4S8Kernel<fp4::Fp4ScaleFmt::F16>::HD == kHd);

uint64_t checks = 0, failures = 0;

void check(bool ok, const std::string& what) {
    ++checks;
    if (!ok) {
        if (++failures <= 80) std::printf("FAIL %s\n", what.c_str());
    }
}

uint64_t mix64(uint64_t v) {
    v += 0x9e3779b97f4a7c15ull;
    v = (v ^ (v >> 30)) * 0xbf58476d1ce4e5b9ull;
    v = (v ^ (v >> 27)) * 0x94d049bb133111ebull;
    return v ^ (v >> 31);
}

float uniform_signed(uint64_t s) {
    const uint32_t u = uint32_t(mix64(s) >> 40);   // 24 random bits
    return float(u) * (1.0f / 8388608.0f) - 1.0f;  // [-1, 1)
}

template <class F>
void parallel(size_t n, F f) {
    if (!n) return;
    const size_t nt = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 16);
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

// ------------------------------- strict CLI (no environment reads) ------------------------------------------

struct CliError : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Cli {
    bool do_verify = true, do_bench = true;
    bool verify_flag_seen = false, bench_flag_seen = false, rounds_seen = false, seq_seen = false;
    int rounds = 8;
    bool has_seq = false;
    int seq = 0;
};

long parse_long_strict(const std::string& s, long lo, long hi, const char* what) {
    if (s.empty()) throw CliError(std::string("empty value for ") + what);
    for (char c : s) {
        if (c < '0' || c > '9') throw CliError(std::string("non-digit in value for ") + what + ": " + s);
    }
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
            if (c.verify_flag_seen) throw CliError("duplicate --verify-only");
            c.verify_flag_seen = true;
            c.do_verify = true;
            c.do_bench = false;
        } else if (a == "--bench-only") {
            if (c.bench_flag_seen) throw CliError("duplicate --bench-only");
            c.bench_flag_seen = true;
            c.do_bench = true;
            c.do_verify = false;
        } else if (a == "--rounds") {
            if (c.rounds_seen) throw CliError("duplicate --rounds");
            if (i + 1 >= argc) throw CliError("--rounds requires a value");
            c.rounds = int(parse_long_strict(argv[++i], 1, 1000, "--rounds"));
            c.rounds_seen = true;
        } else if (a == "--seq") {
            if (c.seq_seen) throw CliError("duplicate --seq");
            if (i + 1 >= argc) throw CliError("--seq requires a value");
            const long s = parse_long_strict(argv[++i], 512, 1 << 20, "--seq");
            if (s % 8 != 0) throw CliError("--seq must be a multiple of 8");
            c.seq = int(s);
            c.has_seq = true;
            c.seq_seen = true;
        } else {
            throw CliError("unknown or unexpected argument: " + a);
        }
    }
    if (c.verify_flag_seen && c.bench_flag_seen)
        throw CliError("conflicting flags: --verify-only and --bench-only");
    return c;
}

void print_usage(FILE* f, const char* argv0) {
    std::fprintf(f,
                 "Usage: %s [--verify-only | --bench-only] [--rounds N] [--seq S]\n"
                 "  --rounds N   cold rounds per S (1..1000, default 8)\n"
                 "  --seq S      sequence length S (512..1048576, multiple of 8; default {16384,65536})\n",
                 argv0);
}

// ------------------------------- device buffers -----------------------------------------------

template <class T>
struct GBuf {
    sycl::queue& q;
    T* p = nullptr;
    size_t n = 0;
    GBuf(sycl::queue& q_, size_t n_) : q(q_), n(n_) {
        p = sycl::aligned_alloc_device<T>(64, std::max<size_t>(n, 64), q);
        if (!p) throw std::runtime_error("device allocation failed");
    }
    GBuf(const GBuf&) = delete;
    GBuf& operator=(const GBuf&) = delete;
    ~GBuf() {
        try { q.wait(); } catch (...) {}
        sycl::free(p, q);
    }
    void put(const T* src, size_t count) {
        if (count) q.memcpy(p, src, count * sizeof(T)).wait_and_throw();
    }
    void put(const std::vector<T>& v) { put(v.data(), v.size()); }
};

// One output slice bracketed by 256-byte 0x7e byte guards on each side (slice pointer is 64-byte aligned).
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

    // Downloads the whole bracketed allocation, checks 0x7e byte guards on both sides and that the active
    // slice is not untouched 0x7e fill, and returns the active payload.
    std::vector<T> read_verified(const std::string& label) const {
        q.wait_and_throw();
        std::vector<uint8_t> b(total_bytes());
        q.memcpy(b.data(), raw, b.size()).wait_and_throw();
        bool lead_ok = true, tail_ok = true, any_written = false;
        for (size_t i = 0; i < kGuardBytes; ++i) {
            if (b[i] != kFillByte) lead_ok = false;
            if (b[kGuardBytes + payload_bytes() + i] != kFillByte) tail_ok = false;
        }
        for (size_t i = 0; i < payload_bytes(); ++i) {
            if (b[kGuardBytes + i] != kFillByte) { any_written = true; break; }
        }
        check(lead_ok, label + " leading 0x7e byte guard untouched");
        check(tail_ok, label + " trailing 0x7e byte guard untouched");
        check(any_written, label + " active slice written (not all 0x7e)");
        std::vector<T> out(n);
        if (payload_bytes()) std::memcpy(out.data(), b.data() + kGuardBytes, payload_bytes());
        return out;
    }
};

// 128 MiB PRNG L2 flush: pre-filled high-entropy PRNG device buffer copied device-to-device before cold samples.
// Driver memcpy blit compiles no extra SYCL kernel into this TU.
struct L2Flush {
    sycl::queue& q;
    GBuf<uint8_t> src, dst;
    explicit L2Flush(sycl::queue& q_) : q(q_), src(q_, kFlushBytes), dst(q_, kFlushBytes) {
        std::vector<uint64_t> w(kFlushBytes / sizeof(uint64_t));
        parallel(w.size(), [&](size_t i) { w[i] = mix64(uint64_t(i) * 0x9e3779b97f4a7c15ull ^ 0x2a17c5d3e94b8f01ull); });
        src.put(reinterpret_cast<const uint8_t*>(w.data()), kFlushBytes);
        dst.put(reinterpret_cast<const uint8_t*>(w.data()), kFlushBytes);
    }
    void cold() { q.memcpy(dst.p, src.p, kFlushBytes).wait_and_throw(); }
};

// ------------------------------- FP4 host packing and FP32 CPU oracle -----------------------------------

struct HostKvFp4 {
    int S = 0, alloc_rows = 0, kv_dim = kHkv * kHd;
    std::vector<uint8_t> kc, vc, ksc, vsc;   // alloc_rows rows; row strides: codes 128 B, scales 16 B
};

HostKvFp4 make_host_kv(int S, uint64_t seed) {
    HostKvFp4 h;
    h.S = S;
    h.alloc_rows = S + 64;   // slack rows for block scale loads near the end of the cache
    h.kc.assign(size_t(h.alloc_rows) * 128, 0);
    h.vc.assign(size_t(h.alloc_rows) * 128, 0);
    h.ksc.assign(size_t(h.alloc_rows) * 16, 0);
    h.vsc.assign(size_t(h.alloc_rows) * 16, 0);
    std::vector<float> kf(size_t(S) * h.kv_dim), vf(size_t(S) * h.kv_dim);
    parallel(size_t(S), [&](size_t r) {
        for (int head = 0; head < kHkv; ++head) {
            for (int g = 0; g < 4; ++g) {
                const size_t grp = (r * kHkv + size_t(head)) * 4 + size_t(g);
                const float mult = std::exp2(float(int(mix64(grp * 1315423911ull + seed) % 13u) - 6));
                float* kp = kf.data() + r * h.kv_dim + head * kHd + g * 32;
                float* vp = vf.data() + r * h.kv_dim + head * kHd + g * 32;
                for (int i = 0; i < 32; ++i) {
                    kp[i] = uniform_signed(seed + grp * 9973ull + size_t(i) * 17ull) * mult;
                    vp[i] = uniform_signed(seed ^ (0x5bd1e995ull + grp * 7919ull + size_t(i) * 31ull)) * mult;
                }
            }
        }
    });
    parallel(size_t(S), [&](size_t r) {
        fp4::pack_fp4_row_cpu(kf.data() + r * h.kv_dim, h.kv_dim, h.kc.data() + r * 128, h.ksc.data() + r * 16,
                              fp4::Fp4ScaleFmt::F16);
        fp4::pack_fp4_row_cpu(vf.data() + r * h.kv_dim, h.kv_dim, h.vc.data() + r * 128, h.vsc.data() + r * 16,
                              fp4::Fp4ScaleFmt::F16);
    });
    return h;
}

void unpack_kv_deq(const HostKvFp4& h, std::vector<float>& k_deq, std::vector<float>& v_deq) {
    k_deq.resize(size_t(h.S) * h.kv_dim);
    v_deq.resize(size_t(h.S) * h.kv_dim);
    parallel(size_t(h.S), [&](size_t r) {
        fp4::unpack_fp4_row_cpu(h.kc.data() + r * 128, h.ksc.data() + r * 16, h.kv_dim, fp4::Fp4ScaleFmt::F16,
                                k_deq.data() + r * h.kv_dim);
        fp4::unpack_fp4_row_cpu(h.vc.data() + r * 128, h.vsc.data() + r * 16, h.kv_dim, fp4::Fp4ScaleFmt::F16,
                                v_deq.data() + r * h.kv_dim);
    });
}

std::vector<float> make_q(int M, uint64_t seed) {
    std::vector<float> q(size_t(M) * kHq * kHd);
    parallel(size_t(M), [&](size_t m) {
        for (int i = 0; i < kHq * kHd; ++i)
            q[m * kHq * kHd + size_t(i)] = uniform_signed(seed + m * 65537ull + size_t(i) * 13ull);
    });
    return q;
}

struct Cmp {
    double rel_l2 = 0.0, max_abs = 0.0;
    size_t nonfinite_got = 0, nonfinite_ref = 0, untouched_fill = 0, compared = 0;
};

// FP32 CPU reference attention over the exact unpacked FP4 K/V values, causal up to pos = pos0 + m
// (swa_window = 0 for global layers). Compares `rows` (query row indices) across all 32 heads; scans the FULL
// GPU output for NaN/Inf and untouched 0x7e7e7e7e words. KV row stride: 256 floats ([kvh][dim]); Q/out: [M][32][128].
Cmp cpu_oracle_cmp(const std::vector<float>& got, const std::vector<float>& Q, const std::vector<float>& k_deq,
                   const std::vector<float>& v_deq, int S_kv, int M, int pos0, float scale,
                   const std::vector<int>& rows) {
    struct Acc {
        double num = 0.0, den = 0.0, max_abs = 0.0;
        size_t compared = 0, nonfinite_ref = 0;
    };
    Cmp agg;
    for (size_t i = 0; i < got.size(); ++i) {
        const float v = got[i];
        if (!std::isfinite(v)) ++agg.nonfinite_got;
        uint32_t bits = 0;
        std::memcpy(&bits, &v, 4);
        if (bits == kFillWord) ++agg.untouched_fill;
    }

    const size_t nt = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 16);
    const size_t chunks = std::min(nt, std::max<size_t>(rows.size(), 1));
    std::vector<Acc> part(chunks);
    parallel(chunks, [&](size_t c) {
        Acc a;
        std::vector<float> sc(static_cast<size_t>(S_kv)), w(static_cast<size_t>(S_kv)), ref(kHd);
        for (size_t ri = c; ri < rows.size(); ri += chunks) {
            const int m = rows[ri];
            const int pos = pos0 + m;
            const int hi = std::min(pos, S_kv - 1);
            if (m < 0 || m >= M || hi < 0) continue;
            for (int h = 0; h < kHq; ++h) {
                const int kvh = h / kXmx;
                const float* qp = Q.data() + (size_t(m) * kHq + size_t(h)) * kHd;
                float mx = -std::numeric_limits<float>::infinity();
                for (int j = 0; j <= hi; ++j) {
                    const float* kp = k_deq.data() + size_t(j) * (kHkv * kHd) + size_t(kvh * kHd);
                    float s = 0.0f;
                    for (int d = 0; d < kHd; ++d) s += qp[d] * kp[d];
                    const float sj = s * scale;
                    sc[size_t(j)] = sj;
                    if (sj > mx) mx = sj;
                }
                float sum = 0.0f;
                for (int j = 0; j <= hi; ++j) {
                    const float e = std::exp(sc[size_t(j)] - mx);
                    w[size_t(j)] = e;
                    sum += e;
                }
                for (int d = 0; d < kHd; ++d) {
                    float acc = 0.0f;
                    for (int j = 0; j <= hi; ++j) {
                        const float* vp = v_deq.data() + size_t(j) * (kHkv * kHd) + size_t(kvh * kHd);
                        acc += w[size_t(j)] * vp[d];
                    }
                    ref[size_t(d)] = sum > 0.0f ? acc / sum : 0.0f;
                }
                const float* gp = got.data() + (size_t(m) * kHq + size_t(h)) * kHd;
                for (int d = 0; d < kHd; ++d) {
                    const float g = gp[d], r = ref[size_t(d)];
                    if (!std::isfinite(r)) ++a.nonfinite_ref;
                    if (std::isfinite(g) && std::isfinite(r)) {
                        const double err = double(g) - double(r);
                        a.num += err * err;
                        a.den += double(r) * double(r);
                        const double ab = std::fabs(err);
                        if (ab > a.max_abs) a.max_abs = ab;
                    } else {
                        a.num += 1.0e30;
                        a.den += 1.0;
                    }
                    ++a.compared;
                }
            }
        }
        part[c] = a;
    });
    double num = 0.0, den = 0.0;
    for (const Acc& a : part) {
        num += a.num;
        den += a.den;
        agg.max_abs = std::max(agg.max_abs, a.max_abs);
        agg.nonfinite_ref += a.nonfinite_ref;
        agg.compared += a.compared;
    }
    agg.rel_l2 = den > 0.0 ? std::sqrt(num / den) : (num > 0.0 ? 1e30 : 0.0);
    return agg;
}

bool output_all_finite_and_written(const std::vector<float>& v) {
    for (float x : v) {
        if (!std::isfinite(x)) return false;
        uint32_t bits = 0;
        std::memcpy(&bits, &x, 4);
        if (bits == kFillWord) return false;
    }
    return true;
}

void host_self_checks() {
    bool e2m1_match = true;
    for (uint32_t c = 0; c < 16; ++c) {
        // E2M1x2 integer units: {0,1,2,3,4,6,8,12} with sign bit 3.
        if (int(std::lround(dsv::e2m1_value(c))) != fp4::code_units(c)) e2m1_match = false;
    }
    check(e2m1_match, "dsv::e2m1_value matches fp4::code_units (E2M1x2 units) for all 16 codes");

    std::vector<float> x(4096), y(4096);
    for (size_t i = 0; i < x.size(); ++i) x[i] = uniform_signed(i * 1237ull + 99) * std::exp2(float(int(i % 9) - 4));
    std::vector<uint8_t> codes(4096 / 2), sc(4096 / 32 * 2);
    fp4::pack_fp4_row_cpu(x.data(), 4096, codes.data(), sc.data(), fp4::Fp4ScaleFmt::F16);
    fp4::unpack_fp4_row_cpu(codes.data(), sc.data(), 4096, fp4::Fp4ScaleFmt::F16, y.data());
    double num = 0.0, den = 0.0;
    for (size_t i = 0; i < x.size(); ++i) {
        num += double(x[i] - y[i]) * double(x[i] - y[i]);
        den += double(x[i]) * double(x[i]);
    }
    const double rt = den > 0.0 ? std::sqrt(num / den) : 1.0;
    check(rt < 0.25, "FP4-G32-F16 host pack/unpack round-trip relL2 < 0.25");
}

// ------------------------------- baseline EsimdFa2Attn128Fp4S8Kernel -----------------------------------

using BaseFp4Kernel = fp4::EsimdFa2Attn128Fp4S8Kernel<fp4::Fp4ScaleFmt::F16>;

struct BaselineRun {
    sycl::queue& q;
    int S_kv, M, pos0;
    HostKvFp4 hkv;
    std::vector<float> q_host;
    GBuf<float> dq;
    GBuf<uint8_t> dkc, dksc, dvc, dvsc;
    GuardedBuf<float> dout;
    fp4::Fa2Fp4Args args{};

    BaselineRun(sycl::queue& q_, int S_kv_, int M_, int pos0_, uint64_t seed)
        : q(q_), S_kv(S_kv_), M(M_), pos0(pos0_), hkv(make_host_kv(S_kv_, seed)), q_host(make_q(M_, seed + 77)),
          dq(q_, q_host.size()), dkc(q_, hkv.kc.size()), dksc(q_, hkv.ksc.size()), dvc(q_, hkv.vc.size()),
          dvsc(q_, hkv.vsc.size()), dout(q_, size_t(M_) * kHq * kHd) {
        dq.put(q_host);
        dkc.put(hkv.kc);
        dksc.put(hkv.ksc);
        dvc.put(hkv.vc);
        dvsc.put(hkv.vsc);
        args.Q = dq.p;
        args.kv = {dkc.p, dksc.p, dvc.p, dvsc.p};
        args.out = dout.p;
        args.M = M;
        args.pos0 = pos0;
        args.n_heads = kHq;
        args.n_kv_heads = kHkv;
        args.swa_window = 0;
        args.scale = kScale;
    }

    void launch() { q.parallel_for(BaseFp4Kernel::range(args), BaseFp4Kernel{args}); }

    std::vector<float> run_and_read(const std::string& label) {
        dout.fill_poison();
        launch();
        return dout.read_verified(label);
    }
};

void verify_case(sycl::queue& q, int S_kv, int M, int pos0, const std::vector<int>& rows, const std::string& tag) {
    BaselineRun br(q, S_kv, M, pos0, 0x2a1000ull + uint64_t(S_kv));
    const auto got = br.run_and_read(tag + " baseline out");
    std::vector<float> kd, vd;
    unpack_kv_deq(br.hkv, kd, vd);
    const Cmp c = cpu_oracle_cmp(got, br.q_host, kd, vd, S_kv, M, pos0, kScale, rows);
    check(c.nonfinite_got == 0, tag + " baseline output no NaN/Inf");
    check(c.nonfinite_ref == 0, tag + " FP32 CPU oracle no NaN/Inf");
    check(c.untouched_fill == 0, tag + " no untouched 0x7e7e7e7e words in active output");
    check(c.compared > 0 && std::isfinite(c.rel_l2) && c.rel_l2 <= kRelL2Gate,
          tag + " baseline relL2 vs FP32 CPU oracle <= " + std::to_string(kRelL2Gate));
    std::printf("VERIFY_FP4_PF %s S=%d M=%d pos0=%d oracle_rows=%zu relL2=%.6e max_abs=%.6e nonfinite=%zu untouched=%zu\n",
                tag.c_str(), S_kv, M, pos0, rows.size(), c.rel_l2, c.max_abs, c.nonfinite_got, c.untouched_fill);
    std::fflush(stdout);
}

struct TimingSet {
    double cold_median_us = 0.0, warm_median_us = 0.0, warm_burst_us = 0.0;
    bool all_samples_positive = false;
};

TimingSet time_cold_and_warm(sycl::queue& q, L2Flush& flush, int rounds, const std::function<void()>& fn) {
    TimingSet t;
    std::vector<double> cold, warm;
    bool ok = true;
    for (int r = 0; r < rounds; ++r) {
        flush.cold();
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        q.wait_and_throw();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        if (!(us > 0.0) || !std::isfinite(us)) ok = false;
        cold.push_back(us);
    }
    for (int k = 0; k < 30; ++k) {
        const auto t0 = std::chrono::steady_clock::now();
        fn();
        q.wait_and_throw();
        const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
        if (!(us > 0.0) || !std::isfinite(us)) ok = false;
        warm.push_back(us);
    }
    fn();
    q.wait_and_throw();
    const auto b0 = std::chrono::steady_clock::now();
    for (int k = 0; k < 60; ++k) fn();
    q.wait_and_throw();
    const double burst_us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - b0).count() / 60.0;
    if (!(burst_us > 0.0) || !std::isfinite(burst_us)) ok = false;

    t.cold_median_us = median(cold);
    t.warm_median_us = median(warm);
    t.warm_burst_us = burst_us;
    t.all_samples_positive = ok;
    return t;
}

void bench_baseline(sycl::queue& q, L2Flush& flush, int S, int rounds) {
    BaselineRun br(q, S, kM, S - kM, 0xbeef0000ull + uint64_t(S));
    for (int i = 0; i < 3; ++i) br.launch();
    q.wait_and_throw();

    // Guard/finite sanity on the benched arm itself (also covers --bench-only mode).
    const auto pre = br.run_and_read("bench_baseline pre out S=" + std::to_string(S));
    check(output_all_finite_and_written(pre), "bench_baseline pre-run finite and fully written");

    const TimingSet t = time_cold_and_warm(q, flush, rounds, [&] { br.launch(); });
    check(t.all_samples_positive, "bench_baseline all samples positive");
    const auto post = br.dout.read_verified("bench_baseline post out S=" + std::to_string(S));
    check(output_all_finite_and_written(post), "bench_baseline post-run finite and fully written");

    const double kv_bytes = double(S) * double(fp4::fp4_pair_bytes(size_t(kHkv * kHd), fp4::Fp4ScaleFmt::F16));
    std::printf("BENCH_FP4_PF_FMT=F16 S=%d M=%d hd=%d hq=%d hkv=%d cold_us=%.2f warm_us=%.2f warm_burst_us=%.2f "
                "min_kv_GBps_cold=%.1f\n",
                S, kM, kHd, kHq, kHkv, t.cold_median_us, t.warm_median_us, t.warm_burst_us,
                kv_bytes / (t.cold_median_us * 1e3));
    std::fflush(stdout);
}

// ------------------------------- Track B slab hook (B70_2AU_TEST_SLAB) ----------------------------------
#ifdef B70_2AU_TEST_SLAB
// Layout contract handed to Track B Opus's kernels (Q8 slab compatible with q8s8v2::tile / Fa2Q8Args style):
//   codes  kq8, vq8 : int8  [row][kvh=2][128] — EXACT E2M1x2 integer units {0,+-1,+-2,+-3,+-4,+-6,+-8,+-12}
//   steps  ksc, vsc : half  [row][kvh=2][4]   — FP16 group steps (step_value of the F16 FP4 group = amax/12 scale),
//                     so dequant value == units * step == what unpack_fp4_row_cpu produces.

struct SlabDeqView {
    const uint8_t *kc, *vc;
    const uint16_t *ksc_fp16, *vsc_fp16;
    int8_t *kq8, *vq8;
    uint16_t *ksc_out, *vsc_out;
    int rows, kv_heads = kHkv, hd = kHd;
};

struct SlabFa2View {
    const float* Q;
    const int8_t *kq8, *vq8;
    const uint16_t *ksc, *vsc;
    float* out;
    int M, pos0, S_keys, n_heads = kHq, n_kv_heads = kHkv, hd = kHd;
    float scale;
};

// DeqFp4ToQ8Kernel on its own, for the whole view as one slab.
[[maybe_unused]] bool launch_deq_fp4_to_q8(sycl::queue& q, const SlabDeqView& v) {
#ifdef B70_2AU_SLAB_WIRED
    using DeqK = B70_2AU_SLAB_NS::DeqFp4ToQ8Kernel;
    const B70_2AU_SLAB_NS::DeqFp4ToQ8Args a{v.kc, reinterpret_cast<const uint8_t*>(v.ksc_fp16), v.vc,
                                            reinterpret_cast<const uint8_t*>(v.vsc_fp16), v.kq8, v.vq8,
                                            reinterpret_cast<sycl::half*>(v.ksc_out), reinterpret_cast<sycl::half*>(v.vsc_out), v.rows};
    q.parallel_for(DeqK::range(a), DeqK{a});
    return true;
#else
    (void)q;
    (void)v;
    return false;
#endif
}

// Fa2Fp4SlabKernel (q8s8v2::tile on the L2-resident slab) on its own, as the first and last slab, so without a running state.
[[maybe_unused]] bool launch_fa2_fp4_slab(sycl::queue& q, const SlabFa2View& v) {
#ifdef B70_2AU_SLAB_WIRED
    using SlabK = B70_2AU_SLAB_NS::Fa2Fp4SlabKernel;
    const B70_2AU_SLAB_NS::Fa2Fp4SlabArgs a{v.Q, v.kq8, v.vq8, reinterpret_cast<const sycl::half*>(v.ksc),
                                            reinterpret_cast<const sycl::half*>(v.vsc), nullptr, nullptr, v.out, v.M, v.pos0,
                                            v.n_heads, 0, v.S_keys, v.scale, true, true};
    q.parallel_for(SlabK::range(a), SlabK{a});
    return true;
#else
    (void)q;
    (void)v;
    return false;
#endif
}

struct SlabDevice {
    GuardedBuf<int8_t> kq8, vq8;
    GuardedBuf<uint16_t> ksc, vsc;   // FP16 half bits; reinterpret_cast<const uint16_t*> from kernel or vice versa
    GuardedBuf<float> out;

    SlabDevice(sycl::queue& q, int S_slab)
        : kq8(q, size_t(S_slab) * kHkv * kHd), vq8(q, size_t(S_slab) * kHkv * kHd),
          ksc(q, size_t(S_slab) * kHkv * 4), vsc(q, size_t(S_slab) * kHkv * 4),
          out(q, size_t(kM) * kHq * kHd) {}

    size_t payload_bytes() const {
        return kq8.payload_bytes() + vq8.payload_bytes() + ksc.payload_bytes() + vsc.payload_bytes();
    }
    void fill_poison() {
        kq8.fill_poison();
        vq8.fill_poison();
        ksc.fill_poison();
        vsc.fill_poison();
        out.fill_poison();
    }
};

#ifdef B70_2AU_SLAB_WIRED
size_t count_bit_diffs(const std::vector<float>& a, const std::vector<float>& b) {
    size_t n = a.size() == b.size() ? 0 : std::max(a.size(), b.size());
    for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) n += std::memcmp(&a[i], &b[i], 4) != 0;
    return n;
}

// The production launcher, all slabs, against the baseline kernel (same bits) and the FP32 CPU oracle.
void verify_slab_launch(sycl::queue& q, int S, int M, int pos0, const std::vector<int>& rows, const std::string& tag) {
    BaselineRun br(q, S, M, pos0, 0x51ab000ull + uint64_t(S) * 31 + uint64_t(M));
    const auto base = br.run_and_read(tag + " baseline out");
    GuardedBuf<uint8_t> scratch(q, fp4::kFp4SlabScratchBytes);
    br.dout.fill_poison();
    check(fp4::try_launch_fa2_128_fp4_slab(q, br.args, fp4::Fp4ScaleFmt::F16, kHd, scratch.p, scratch.n), tag + " slab launch accepted");
    const auto got = br.dout.read_verified(tag + " slab out");
    (void)scratch.read_verified(tag + " slab scratch");
    std::vector<float> kd, vd;
    unpack_kv_deq(br.hkv, kd, vd);
    const Cmp c = cpu_oracle_cmp(got, br.q_host, kd, vd, S, M, pos0, kScale, rows);
    const size_t diffs = count_bit_diffs(got, base);
    check(c.nonfinite_got == 0 && c.nonfinite_ref == 0 && c.untouched_fill == 0, tag + " slab output finite and fully written");
    check(c.compared > 0 && std::isfinite(c.rel_l2) && c.rel_l2 <= kRelL2Gate, tag + " slab relL2 vs FP32 CPU oracle <= gate");
    check(diffs == 0, tag + " slab output has the bits of EsimdFa2Attn128Fp4S8Kernel");
    // Again with Q in the place of out.
    auto in_place = br.args;
    in_place.Q = in_place.out;
    q.memcpy(br.dout.p, br.dq.p, br.dout.payload_bytes()).wait_and_throw();
    check(fp4::try_launch_fa2_128_fp4_slab(q, in_place, fp4::Fp4ScaleFmt::F16, kHd, scratch.p, scratch.n), tag + " in-place launch accepted");
    const size_t in_place_diffs = count_bit_diffs(br.dout.read_verified(tag + " in-place slab out"), base);
    check(in_place_diffs == 0, tag + " in-place slab output has the bits of the baseline");
    std::printf("VERIFY_SLAB_LAUNCH %s S=%d M=%d pos0=%d slabs=%d relL2=%.6e max_abs=%.6e nonfinite=%zu bit_diffs_vs_base=%zu "
                "in_place_bit_diffs_vs_base=%zu\n", tag.c_str(), S, M, pos0, (pos0 + M + fp4::kFp4SlabKeys - 1) / fp4::kFp4SlabKeys, c.rel_l2,
                c.max_abs, c.nonfinite_got, diffs, in_place_diffs);
    std::fflush(stdout);
}

// The two kernels over slabs with edges of the test's choice. The launcher makes slabs of equal size, so its chunks lie whole in the last one: total / slabs
// is over 8192 keys, a chunk is 512 at most. Rows that end before a slab, and with them the early exit of a middle slab, need edges from here.
void verify_slab_edges(sycl::queue& q, int S, int M, int pos0, const std::vector<int>& edges, const std::string& tag) {
    BaselineRun br(q, S, M, pos0, 0xed6e000ull + uint64_t(S));
    const auto base = br.run_and_read(tag + " baseline out");
    GuardedBuf<uint8_t> scratch(q, fp4::kFp4SlabScratchBytes);
    auto* const kq = reinterpret_cast<int8_t*>(scratch.p);
    int8_t* const vq = kq + fp4::kFp4SlabCodeBytes;
    auto* const ks = reinterpret_cast<sycl::half*>(vq + fp4::kFp4SlabCodeBytes);
    auto* const vs = ks + fp4::kFp4SlabStepBytes / 2;
    auto* const acc = reinterpret_cast<float*>(vs + fp4::kFp4SlabStepBytes / 2);
    float* const ms = acc + fp4::kFp4SlabAccBytes / sizeof(float);
    br.dout.fill_poison();
    for (size_t i = 0; i + 1 < edges.size(); ++i) {
        const int begin = edges[i], end = edges[i + 1];
        const fp4::DeqFp4ToQ8Args d{br.dkc.p + size_t(begin) * 128, br.dksc.p + size_t(begin) * 16, br.dvc.p + size_t(begin) * 128,
                                    br.dvsc.p + size_t(begin) * 16, kq, vq, ks, vs, end - begin};
        q.parallel_for(fp4::DeqFp4ToQ8Kernel::range(d), fp4::DeqFp4ToQ8Kernel{d});
        const fp4::Fa2Fp4SlabArgs a{br.dq.p, kq, vq, ks, vs, acc, ms, br.dout.p, M, pos0, kHq, begin, end, kScale, i == 0, i + 2 == edges.size()};
        q.parallel_for(fp4::Fa2Fp4SlabKernel::range(a), fp4::Fa2Fp4SlabKernel{a});
    }
    const auto got = br.dout.read_verified(tag + " slab out");
    (void)scratch.read_verified(tag + " slab scratch");
    const size_t diffs = count_bit_diffs(got, base);
    check(output_all_finite_and_written(got), tag + " slab output finite and fully written");
    check(diffs == 0, tag + " slab output has the bits of EsimdFa2Attn128Fp4S8Kernel");
    std::printf("VERIFY_SLAB_EDGES %s S=%d M=%d pos0=%d slabs=%zu bit_diffs_vs_base=%zu\n", tag.c_str(), S, M, pos0, edges.size() - 1, diffs);
    std::fflush(stdout);
}

// One special FP16 scale at a time in K or V. Inf and NaN: the rows that see the key are NaN whole, as in the baseline, and the others keep their bits.
// Subnormal scales and -0: every row is finite and has the bits of the baseline.
void verify_slab_nonfinite(sycl::queue& q) {
    struct Case { const char* name; int key, head, group; bool v; uint16_t bits; };
    GuardedBuf<uint8_t> scratch(q, fp4::kFp4SlabScratchBytes);
    const auto run = [&](int S, int M, uint64_t seed, const std::vector<Case>& cases) {
        const int pos0 = S - M;
        BaselineRun br(q, S, M, pos0, seed);
        for (const Case& t : cases) {
            const std::string tag = std::string("nonfinite ") + t.name;
            const bool bad_key = (t.bits & 0x7fffu) >= 0x7c00u;
            auto ks = br.hkv.ksc, vs = br.hkv.vsc;
            std::memcpy((t.v ? vs : ks).data() + size_t(t.key) * 16 + size_t(t.head) * 8 + size_t(t.group) * 2, &t.bits, 2);
            br.dksc.put(ks);
            br.dvsc.put(vs);
            const auto base = br.run_and_read(tag + " baseline");
            br.dout.fill_poison();
            check(fp4::try_launch_fa2_128_fp4_slab(q, br.args, fp4::Fp4ScaleFmt::F16, kHd, scratch.p, scratch.n), tag + " launch accepted");
            const auto got = br.dout.read_verified(tag + " slab");
            size_t bad_base = 0, bad_slab = 0, nans = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                const int m = int(i / (kHq * kHd)), head = int(i / kHd % kHq) / kXmx;
                const bool want_nan = bad_key && head == t.head && pos0 + m >= t.key;
                nans += want_nan;
                bad_base += want_nan ? !std::isnan(base[i]) : !std::isfinite(base[i]);
                bad_slab += want_nan ? !std::isnan(got[i]) : std::memcmp(&got[i], &base[i], 4) != 0;
            }
            check(bad_base == 0 && bad_slab == 0, tag + (bad_key ? " NaN exactly in the rows that see the key" : " finite, with the bits of the baseline"));
            std::printf("VERIFY_SLAB_NONFINITE %s bits=0x%04x S=%d want_nan=%zu bad_base=%zu bad_slab=%zu\n", t.name, unsigned(t.bits), S, nans,
                        bad_base, bad_slab);
        }
    };
    constexpr int kS = 20000, kRows = 64, p = kS - kRows;   // two slabs, an edge at key 10016
    run(kS, kRows, 0x1f1f1full, {
        {"K Inf late", p + 20, 0, 1, false, 0x7c00},       {"V Inf late", p + 33, 1, 3, true, 0x7c00},
        {"K NaN early", 77, 1, 0, false, 0x7e00},          {"V -Inf early", 9000, 0, 2, true, 0xfc00},
        {"V NaN early", 4321, 1, 1, true, 0x7e00},         {"V NaN late", p + 41, 0, 0, true, 0x7e00},
        {"K -Inf early", 10015, 0, 3, false, 0xfc00},      {"K -Inf late", p + 7, 1, 2, false, 0xfc00},
        {"K sNaN early", 12345, 0, 2, false, 0x7c01},      {"V sNaN late", p + 50, 1, 0, true, 0x7c01},
        {"K -sNaN late", p + 15, 1, 3, false, 0xfc01},     {"V -sNaN early", 10016, 0, 1, true, 0xfc01},
        {"K subnormal min", 100, 0, 0, false, 0x0001},     {"V subnormal min", p + 3, 1, 1, true, 0x0001},
        {"K subnormal max", p + 30, 1, 2, false, 0x03ff},  {"V subnormal max", 11000, 0, 3, true, 0x03ff},
        {"K -0", p + 1, 0, 1, false, 0x8000},              {"V -0", 5000, 1, 2, true, 0x8000}});
    // Row 0 sees key 0 alone.
    run(kRows, kRows, 0x2e2e2eull, {
        {"only key, K NaN", 0, 0, 0, false, 0x7e00},       {"only key, K -Inf", 0, 1, 3, false, 0xfc00},
        {"only key, V Inf", 0, 0, 2, true, 0x7c00},        {"only key, V sNaN", 0, 1, 1, true, 0x7c01},
        {"only key, K subnormal", 0, 0, 1, false, 0x0001}, {"only key, K -0", 0, 1, 0, false, 0x8000},
        {"only key, V -0", 0, 0, 3, true, 0x8000}});
    std::fflush(stdout);
}

void verify_slab_refusals(sycl::queue& q) {
    constexpr int S = 1024, M = 64;
    BaselineRun br(q, S, M, S - M, 0x4efull);
    GuardedBuf<uint8_t> scratch(q, fp4::kFp4SlabScratchBytes + 64);
    const auto F16 = fp4::Fp4ScaleFmt::F16;
    const size_t n = fp4::kFp4SlabScratchBytes;
    const auto ok = [&](const fp4::Fa2Fp4Args& a, fp4::Fp4ScaleFmt f, const void* p, size_t b) { return fp4::fa2_128_fp4_slab_ok(a, f, kHd, p, b); };
    const auto with = [&](auto&& change) { auto a = br.args; change(a); return a; };
    check(ok(br.args, F16, scratch.p, n), "slab accepts the plain case");
    check(!ok(br.args, fp4::Fp4ScaleFmt::E8M0, scratch.p, n), "slab refuses E8M0");
    check(!ok(br.args, F16, scratch.p, n - 1), "slab refuses a short scratch");
    check(!ok(br.args, F16, scratch.p + 8, n), "slab refuses an unaligned scratch");
    check(!ok(br.args, F16, nullptr, n), "slab refuses no scratch");
    check(!ok(with([](auto& a) { a.M = 31; }), F16, scratch.p, n), "slab refuses 31 rows");
    check(!ok(with([](auto& a) { a.M = 513; }), F16, scratch.p, n), "slab refuses 513 rows");
    check(!ok(with([](auto& a) { a.swa_window = 512; }), F16, scratch.p, n), "slab refuses a sliding window");
    check(!ok(with([&](auto& a) { a.out = reinterpret_cast<float*>(scratch.p + n - 64); }), F16, scratch.p, n), "slab refuses out in the scratch");
    check(!ok(with([&](auto& a) { a.Q = reinterpret_cast<const float*>(scratch.p); }), F16, scratch.p, n), "slab refuses Q in the scratch");
    check(!ok(with([&](auto& a) { a.kv.k = scratch.p - 64; }), F16, scratch.p, n), "slab refuses K that runs into the scratch");
    check(!ok(with([&](auto& a) { a.kv.v_sc = scratch.p + 128; }), F16, scratch.p, n), "slab refuses the scales of V in the scratch");
    check(!ok(br.args, F16, reinterpret_cast<const void*>(~uintptr_t(63)), n), "slab refuses a scratch that wraps");
    auto* const out = reinterpret_cast<uint8_t*>(br.args.out);
    check(!ok(with([&](auto& a) { a.kv.k = out; }), F16, scratch.p, n), "slab refuses K at out");
    check(!ok(with([&](auto& a) { a.kv.v = out; }), F16, scratch.p, n), "slab refuses V at out");
    check(!ok(with([&](auto& a) { a.kv.k_sc = out; }), F16, scratch.p, n), "slab refuses the scales of K at out");
    check(!ok(with([&](auto& a) { a.kv.v_sc = out; }), F16, scratch.p, n), "slab refuses the scales of V at out");
    check(!ok(with([](auto& a) { a.Q = a.out + 16; }), F16, scratch.p, n), "slab refuses Q 16 floats into out");
    check(ok(with([](auto& a) { a.Q = a.out; }), F16, scratch.p, n), "slab accepts Q at out");
    check(!ok(with([&](auto& a) { a.out = reinterpret_cast<float*>(scratch.p), a.Q = a.out; }), F16, scratch.p, n),
          "slab refuses Q at out in the scratch");
    check(fp4::fp4_slab_overlap(scratch.p, 64, scratch.p + 63, 1) && !fp4::fp4_slab_overlap(scratch.p, 64, scratch.p + 64, 1),
          "overlap is exact at the end of a span");
    q.wait_and_throw();
}

// Baseline against the production launcher, {base, slab, slab, base} per round, each cold sample after an L2 flush.
void bench_slab_launch(sycl::queue& q, L2Flush& flush, int S, int M, int pos0, int rounds) {
    BaselineRun br(q, S, M, pos0, 0xabcd000ull + uint64_t(S));
    GBuf<uint8_t> scratch(q, fp4::kFp4SlabScratchBytes);
    bool launched = true;
    const auto run = [&](bool slab) {
        const auto t0 = std::chrono::steady_clock::now();
        if (slab) launched = fp4::try_launch_fa2_128_fp4_slab(q, br.args, fp4::Fp4ScaleFmt::F16, kHd, scratch.p, scratch.n) && launched;
        else br.launch();
        q.wait_and_throw();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
    };
    for (int i = 0; i < 3; ++i) run(false), run(true);
    std::vector<double> cold[2], warm[2];
    for (int r = 0; r < rounds; ++r)
        for (const bool slab : {false, true, true, false}) flush.cold(), cold[slab].push_back(run(slab));
    for (int r = 0; r < 2 * rounds; ++r)
        for (const bool slab : {false, true, true, false}) run(slab), warm[slab].push_back(run(slab));   // the first one warms the L2 for its own arm
    check(launched, "bench slab launches accepted");
    check(output_all_finite_and_written(br.dout.read_verified("bench slab out")), "bench slab output finite and written");
    const double bc = median(cold[0]), sc = median(cold[1]), bw = median(warm[0]), sw = median(warm[1]);
    std::printf("BENCH_SLAB_LAUNCH S=%d M=%d pos0=%d base_cold_us=%.2f slab_cold_us=%.2f cold_speedup=%.3f base_warm_us=%.2f slab_warm_us=%.2f "
                "warm_speedup=%.3f\n", S, M, pos0, bc, sc, bc / sc, bw, sw, bw / sw);
    std::fflush(stdout);
}
#endif

void run_slab_hook(sycl::queue& q, L2Flush* flush, bool do_verify, bool do_bench, int rounds, const std::vector<int>& seqs) {
    // 16K slab budget check is unconditional whenever the hook is compiled in.
    check(kSlabL2BudgetBytes <= kL2Bytes, "2AU slab budget 16.625 MiB <= 24 MiB L2");

    BaselineRun base(q, kSlabSeq, kM, kSlabSeq - kM, 0x2a2a16384ull);
    SlabDevice slab(q, kSlabSeq);
    check(slab.payload_bytes() <= kSlabL2BudgetBytes, "2AU 16K slab codes+steps payload fits inside 16.625 MiB budget");

    const auto base_ref_out = base.run_and_read("2AU baseline ref out S=16384");
    check(output_all_finite_and_written(base_ref_out), "2AU baseline ref output finite and fully written");

#ifdef B70_2AU_SLAB_WIRED
    SlabDeqView dv{base.dkc.p, base.dvc.p, reinterpret_cast<const uint16_t*>(base.dksc.p),
                   reinterpret_cast<const uint16_t*>(base.dvsc.p), slab.kq8.p, slab.vq8.p, slab.ksc.p, slab.vsc.p,
                   kSlabSeq, kHkv, kHd};
    SlabFa2View av{base.dq.p, slab.kq8.p, slab.vq8.p, slab.ksc.p, slab.vsc.p, slab.out.p, kM, kSlabSeq - kM, kSlabSeq,
                   kHq, kHkv, kHd, kScale};

    std::vector<float> kd, vd;
    std::vector<int8_t> exp_k(size_t(kSlabSeq) * kHkv * kHd), exp_v(size_t(kSlabSeq) * kHkv * kHd);
    if (do_verify) {
        parallel(size_t(kSlabSeq), [&](size_t r) {
            for (int v = 0; v < kHkv * kHd; ++v) {
                const uint8_t* krow = base.hkv.kc.data() + r * 128;
                const uint8_t* vrow = base.hkv.vc.data() + r * 128;
                exp_k[r * (kHkv * kHd) + size_t(v)] = int8_t(fp4::code_units(fp4::fp4_code_at(krow, v)));
                exp_v[r * (kHkv * kHd) + size_t(v)] = int8_t(fp4::code_units(fp4::fp4_code_at(vrow, v)));
            }
        });

        slab.fill_poison();
        check(launch_deq_fp4_to_q8(q, dv), "DeqFp4ToQ8Kernel launch accepted");
        q.wait_and_throw();
        const auto got_k = slab.kq8.read_verified("slab K int8 codes");
        const auto got_v = slab.vq8.read_verified("slab V int8 codes");
        const auto got_ks = slab.ksc.read_verified("slab K scales");
        const auto got_vs = slab.vsc.read_verified("slab V scales");
        bool scales_finite = true;
        for (size_t i = 0; i < got_ks.size(); ++i) {
            if (!std::isfinite(dsv::half_to_float(got_ks[i])) || !std::isfinite(dsv::half_to_float(got_vs[i])))
                scales_finite = false;
        }
        check(scales_finite, "2AU slab FP16 group scales finite (half_to_float)");

        size_t k_bad = 0, v_bad = 0, k_out_of_set = 0;
        for (size_t i = 0; i < exp_k.size(); ++i) {
            if (got_k[i] != exp_k[i]) ++k_bad;
            if (got_v[i] != exp_v[i]) ++v_bad;
            const int a = std::abs(int(got_k[i]));
            if (!(a == 0 || a == 1 || a == 2 || a == 3 || a == 4 || a == 6 || a == 8 || a == 12)) ++k_out_of_set;
        }
        check(k_bad == 0 && v_bad == 0, "2AU slab DeqFp4ToQ8Kernel exact int8 E2M1x2 codes");
        check(k_out_of_set == 0, "2AU slab int8 codes within E2M1x2 unit set");

        slab.out.fill_poison();
        check(launch_fa2_fp4_slab(q, av), "Fa2Fp4SlabKernel launch accepted");
        q.wait_and_throw();
        const auto got_out = slab.out.read_verified("slab Fa2Fp4SlabKernel out");
        unpack_kv_deq(base.hkv, kd, vd);
        std::vector<int> rows = {0, 1, kM / 4, kM / 2, 3 * kM / 4, kM - 2, kM - 1};
        const Cmp c = cpu_oracle_cmp(got_out, base.q_host, kd, vd, kSlabSeq, kM, kSlabSeq - kM, kScale, rows);
        check(c.nonfinite_got == 0 && c.nonfinite_ref == 0 && c.untouched_fill == 0,
              "2AU slab Fa2Fp4SlabKernel output finite, no NaN/Inf, no 0x7e words");
        check(c.compared > 0 && std::isfinite(c.rel_l2) && c.rel_l2 <= kRelL2Gate,
              "2AU slab Fa2Fp4SlabKernel relL2 vs FP32 CPU oracle <= gate");
        check(count_bit_diffs(got_out, base_ref_out) == 0, "2AU slab output has the bits of EsimdFa2Attn128Fp4S8Kernel");
        size_t sc_bad = 0;
        for (size_t i = 0; i < got_ks.size(); ++i) {
            uint16_t k, v;
            std::memcpy(&k, base.hkv.ksc.data() + 2 * i, 2);
            std::memcpy(&v, base.hkv.vsc.data() + 2 * i, 2);
            sc_bad += (got_ks[i] != k) + (got_vs[i] != v);
        }
        check(sc_bad == 0, "2AU slab FP16 steps copied exactly");
        std::printf("VERIFY_SLAB_2AU S=%d M=%d relL2=%.6e max_abs=%.6e nonfinite=%zu int8_mismatch_k=%zu int8_mismatch_v=%zu\n",
                    kSlabSeq, kM, c.rel_l2, c.max_abs, c.nonfinite_got, k_bad, v_bad);
        std::fflush(stdout);
    }

    if (do_bench && flush) {
        // Pre-dequant slab once so the fa2-only arm measures the L2-resident q8s8v2::tile prefill path alone.
        check(launch_deq_fp4_to_q8(q, dv), "bench DeqFp4ToQ8Kernel launch");
        q.wait_and_throw();
        auto base_fn = [&] { base.launch(); };
        auto e2e_fn = [&] {
            launch_deq_fp4_to_q8(q, dv);
            launch_fa2_fp4_slab(q, av);
        };
        auto fa2_only_fn = [&] { launch_fa2_fp4_slab(q, av); };
        for (int i = 0; i < 3; ++i) base_fn();
        q.wait_and_throw();

        // Paired ABBA-ish cold rounds {base, e2e, fa2_only, fa2_only, e2e, base} per round; L2 flushed before each arm.
        std::vector<double> bc, ec, fc, bw, ew, fw;
        const int order[6] = {0, 1, 2, 2, 1, 0};
        for (int r = 0; r < rounds; ++r) {
            for (int idx : order) {
                flush->cold();
                const auto t0 = std::chrono::steady_clock::now();
                if (idx == 0) base_fn();
                else if (idx == 1) e2e_fn();
                else fa2_only_fn();
                q.wait_and_throw();
                const double us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count();
                if (idx == 0) bc.push_back(us);
                else if (idx == 1) ec.push_back(us);
                else fc.push_back(us);
            }
        }
        for (int k = 0; k < 30; ++k) {
            auto t0 = std::chrono::steady_clock::now();
            base_fn();
            q.wait_and_throw();
            bw.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            t0 = std::chrono::steady_clock::now();
            e2e_fn();
            q.wait_and_throw();
            ew.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
            t0 = std::chrono::steady_clock::now();
            fa2_only_fn();
            q.wait_and_throw();
            fw.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count());
        }
        const double bm = median(bc), em = median(ec), fm = median(fc);
        const double bwm = median(bw), ewm = median(ew), fwm = median(fw);
        check(bm > 0.0 && em > 0.0 && fm > 0.0 && bwm > 0.0 && ewm > 0.0 && fwm > 0.0,
              "2AU slab cold/warm timings positive");
        const auto post_base = slab.out.read_verified("2AU slab post-bench out");
        check(output_all_finite_and_written(post_base), "2AU slab post-bench output finite and fully written");

        std::printf("BENCH_SLAB_2AU S=%d M=%d budget_mib=16.625 base_cold_us=%.2f e2e_cold_us=%.2f fa2only_cold_us=%.2f "
                    "base_warm_us=%.2f e2e_warm_us=%.2f fa2only_warm_us=%.2f cold_speedup_e2e=%.3f "
                    "cold_speedup_fa2only=%.3f warm_speedup_fa2only=%.3f slab_used_mib=%.3f\n",
                    kSlabSeq, kM, bm, em, fm, bwm, ewm, fwm, bm / em, bm / fm, bwm / fwm,
                    double(slab.payload_bytes()) / double(kMiB));
        std::fflush(stdout);
    }

    if (do_verify) {
        std::vector<int> all64(64);
        for (int i = 0; i < 64; ++i) all64[size_t(i)] = i;
        verify_slab_launch(q, 1024, 64, 0, all64, "dense_causal");
        verify_slab_launch(q, 1024, 64, 960, all64, "small_tail");
        verify_slab_launch(q, 20000, 509, 20000 - 509, {0, 1, 254, 503, 504, 508}, "partial_slab_odd_rows");
        // The chunk crosses key 16384, which makes it two slabs, of 8320 keys each: the chunk is whole in the second. verify_slab_edges has one split.
        verify_slab_launch(q, 16640, 512, 16128, {0, 255, 256, 257, 511}, "chunk_over_key_16384");
        verify_slab_launch(q, 16385, 32, 16353, {0, 1, 30, 31}, "one_key_past_one_slab_M32");
        verify_slab_launch(q, 16385, 512, 15873, {0, 1, 256, 510, 511}, "one_key_past_one_slab_M512");
        verify_slab_launch(q, 32769, 33, 32736, {0, 1, 31, 32}, "one_key_past_two_slabs");
        for (int S : seqs) verify_slab_launch(q, S, kM, S - kM, {0, 1, kM / 2, kM - 2, kM - 1}, "fp4_f16_M512");
        verify_slab_edges(q, 16640, 512, 16128, {0, 16384, 16640}, "rows_on_both_sides_of_an_edge");
        verify_slab_edges(q, 49152, 64, 0, {0, 16384, 32768, 49152}, "middle_slab_early_exit");
        verify_slab_nonfinite(q);
        verify_slab_refusals(q);
    }
    if (do_bench && flush) {
        for (int S : seqs) bench_slab_launch(q, *flush, S, kM, S - kM, rounds);
        bench_slab_launch(q, *flush, 1024, 64, 960, rounds);
        bench_slab_launch(q, *flush, 512, 512, 0, rounds);
        bench_slab_launch(q, *flush, 16896, 512, 16384, rounds);
    }
#else
    (void)seqs;
    (void)do_verify;
    (void)do_bench;
    (void)rounds;
    (void)flush;
    std::printf("SKIPPED SLAB_KERNELS_2AU (compile with -DB70_2AU_SLAB_WIRED after wiring DeqFp4ToQ8Kernel and "
                "Fa2Fp4SlabKernel in launch_deq_fp4_to_q8 / launch_fa2_fp4_slab); slab budget checks ran\n");
    std::fflush(stdout);
#endif
}
#endif  // B70_2AU_TEST_SLAB

}  // namespace

int main(int argc, char** argv) {
    Cli cli;
    try {
        cli = parse_cli(argc, argv);
    } catch (const CliError& e) {
        std::fprintf(stderr, "GPU_MUSE_2AU_FP4_PF bad CLI: %s\n", e.what());
        print_usage(stderr, argv[0]);
        return 2;
    }

    try {
        sycl::queue q(sycl::gpu_selector_v, sycl::property::queue::in_order{});
        std::printf("DEVICE %s\n", q.get_device().get_info<sycl::info::device::name>().c_str());
        std::printf("CONFIG hd=%d hq=%d hkv=%d M=%d fmt=FP4-G32-F16 l2_budget_mib=16.625 l2_mib=24 flush_mib=128\n",
                    kHd, kHq, kHkv, kM);
        std::fflush(stdout);

        host_self_checks();

        std::vector<int> seqs;
        if (cli.has_seq) seqs.push_back(cli.seq);
        else {
            seqs.push_back(kDefaultSeqs[0]);
            seqs.push_back(kDefaultSeqs[1]);
        }

        if (cli.do_verify) {
            std::vector<int> all_rows(64);
            for (int i = 0; i < 64; ++i) all_rows[size_t(i)] = i;
            verify_case(q, 1024, 64, 0, all_rows, "small_causal_dense");
            const std::vector<int> rows = {0, 1, kM / 4, kM / 2, 3 * kM / 4, kM - 2, kM - 1};
            for (int S : seqs) verify_case(q, S, kM, S - kM, rows, "fp4_f16_M512");
        }

        std::unique_ptr<L2Flush> flush;
        if (cli.do_bench) {
            flush = std::make_unique<L2Flush>(q);
            for (int S : seqs) bench_baseline(q, *flush, S, cli.rounds);
        }

#ifdef B70_2AU_TEST_SLAB
        if (cli.do_bench && !flush) flush = std::make_unique<L2Flush>(q);
        run_slab_hook(q, flush.get(), cli.do_verify, cli.do_bench, cli.rounds, seqs);
#endif

        q.wait_and_throw();
        const bool ok = failures == 0 && checks > 0;
        std::printf("GPU_MUSE_2AU_FP4_PF %s checks=%llu failures=%llu\n", ok ? "PASS" : "FAIL",
                    static_cast<unsigned long long>(checks), static_cast<unsigned long long>(failures));
        return ok ? 0 : 1;
    } catch (const CliError& e) {
        std::fprintf(stderr, "GPU_MUSE_2AU_FP4_PF bad CLI: %s\n", e.what());
        return 2;
    } catch (const sycl::exception& e) {
        std::printf("GPU_MUSE_2AU_FP4_PF SYCL_EXCEPTION %s\n", e.what());
        return 1;
    } catch (const std::exception& e) {
        std::printf("GPU_MUSE_2AU_FP4_PF EXCEPTION %s\n", e.what());
        return 1;
    }
}
#endif
