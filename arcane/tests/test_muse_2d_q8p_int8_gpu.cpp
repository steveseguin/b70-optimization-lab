// Muse Glimmer 1.5 on one B70, wave 2D: Q8_0 matrices as planar GGML_Q8_0_P (muse_glimmer_q8p_int8.hpp).
//   repack    upload() against a plain CPU split of the blocks and the GPU repack, byte for byte, and its time
//   exact     try_exact() against what launch_gemm runs on the raw rows, bit for bit: GemvMRKernel, launch_gemv_kpar and
//             XmxExactGemmKernel, by themselves and through launch_gemm in and out of a VerifyScope
//   accuracy  the int8 kernels against FP64 on the unrounded weights, and one QuantKernel for Q8_0_P and Q6_K
//   bench     L2-cold microseconds and GB/s of weights
//
//   (no flag)    everything. The last line is GPU_MUSE_2D PASS or FAIL.
//   --only NAME  one stage     --no-bench     --rounds N   ABBA rounds per cell (default 5: ten times per arm)
//   --cell NAME  bench: one cell     --sweep  bench: more ways to split a matrix between threads
//   --model F    repack, exact and accuracy on tensors of this GGUF too
//
// -DQ8P_PART=1 (repack, exact), 2 (accuracy) or 4 (bench), or a sum, builds a part of it faster; a part never prints the full PASS.
//
// Compile with the flags of scripts/build.sh; the bit comparisons mean nothing with others. Times are never a check. The
// activations are synthetic, so the errors compare kernels and scales and are not the errors on model activations.
#include <cstdio>

#if defined(B70_XE_LPG) || defined(B70_SHARED_HOST_ONLY)
// Host-only CPU policy & signed-zero regression for #685 (ASan+UBSan clean):
// verifies wide-vs-narrow family routing (N=512 narrow vs N=528/4096 wide),
// exact_pass_rows chunking, M8/Col16/Fast/Base hierarchy across fresh-process
// B70_MUSE_Q8P_SIMTXMX_{AHEAD,FAST,M8} env combinations, and IEEE-754 signed-zero
// underflow +0.0f normalization without SYCL/device execution.
#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

namespace {
int host_checks = 0, host_failures = 0;
void host_check(bool ok, const std::string& what) {
    ++host_checks;
    if (!ok) {
        ++host_failures;
        std::printf("FAIL %s\n", what.c_str());
    }
}

bool host_env_default_on(const char* name) {
    const char* v = std::getenv(name);
    return !v || std::strcmp(v, "0") != 0;
}
bool host_fast_env() {
    static const bool on = host_env_default_on("B70_MUSE_Q8P_SIMTXMX_FAST");
    return on;
}
bool host_ahead_env() {
    static const bool on = host_env_default_on("B70_MUSE_Q8P_SIMTXMX_AHEAD");
    return on;
}
bool host_m8_env() {
    static const bool on = host_env_default_on("B70_MUSE_Q8P_SIMTXMX_M8");
    return on;
}

// Mirrors try_exact() family routing under default B70_SIMD_WIDE_MAX=32.
int host_family(int N, int M, int kpar_most = 32) {
    const bool kpar = M <= kpar_most;
    return (!kpar || N > 512) ? 0 : (N > 128 ? 1 : 2);
}

int host_exact_pass_rows(int remaining, int family, int force_cols, bool fast, bool ahead) {
    if (family == 0 && !force_cols && fast && ahead && remaining >= 9) return std::min(16, remaining);
    return remaining >= 16 ? 16 : std::min(8, remaining);
}

enum class WideKernel { M8, Col16, Fast, Base };
WideKernel host_wide_kernel(int rows, int force_cols, bool fast, bool ahead, bool m8) {
    if (rows >= 6 && rows <= 8 && !force_cols && fast && ahead && m8) return WideKernel::M8;
    if (rows > 8 && rows <= 16 && !force_cols && fast && ahead) return WideKernel::Col16;
    if (fast && !force_cols) return WideKernel::Fast;
    return WideKernel::Base;
}

std::vector<int> host_pass_schedule(int M, int family, int force_cols, bool fast, bool ahead) {
    std::vector<int> passes;
    for (int m0 = 0; m0 < M;) {
        const int r = host_exact_pass_rows(M - m0, family, force_cols, fast, ahead);
        passes.push_back(r);
        m0 += r;
    }
    return passes;
}

int run_host_env_child(bool exp_ahead, bool exp_fast, bool exp_m8) {
    host_check(host_ahead_env() == exp_ahead, "host child AHEAD env matches");
    host_check(host_fast_env() == exp_fast, "host child FAST env matches");
    host_check(host_m8_env() == exp_m8, "host child M8 env matches");
    const bool fast = host_fast_env(), ahead = host_ahead_env(), m8 = host_m8_env();

    // Family routing: N=512 is narrow (family 1), N=528 and N=4096 are wide (family 0), N=128 is narrow kpar16 (family 2).
    for (int M : {4, 5, 6, 7, 8, 9, 11, 16, 22, 23, 24, 25, 31}) {
        host_check(host_family(128, M) == 2, "N=128 routes narrow kpar16");
        host_check(host_family(384, M) == 1, "N=384 routes narrow kpar8");
        host_check(host_family(512, M) == 1, "N=512 routes narrow kpar8 (not wide)");
        host_check(host_family(528, M) == 0, "N=528 routes wide family 0");
        host_check(host_family(4096, M) == 0, "N=4096 routes wide family 0");
    }

    // M5 boundary never uses M8; M6..8 use M8 iff fast && ahead && m8 && force_cols==0.
    host_check(host_wide_kernel(5, 0, fast, ahead, m8) == (fast ? WideKernel::Fast : WideKernel::Base),
               "M=5 never selects M8");
    for (int r : {6, 7, 8}) {
        const WideKernel want = (fast && ahead && m8) ? WideKernel::M8 : (fast ? WideKernel::Fast : WideKernel::Base);
        host_check(host_wide_kernel(r, 0, fast, ahead, m8) == want, "M=" + std::to_string(r) + " default kernel");
        for (int fc : {1, 2, 4})
            host_check(host_wide_kernel(r, fc, fast, ahead, m8) == WideKernel::Base,
                       "M=" + std::to_string(r) + " force_cols=" + std::to_string(fc) + " selects Base");
    }
    // M9..16: Col16 iff fast && ahead && force_cols==0; pass count splits 8+rest on rollback or force_cols!=0.
    for (int M : {9, 11, 15, 16}) {
        const auto sched = host_pass_schedule(M, 0, 0, fast, ahead);
        const size_t want_passes = (M == 16 || (fast && ahead)) ? 1u : 2u;
        host_check(sched.size() == want_passes, "M=" + std::to_string(M) + " wide pass count");
        if (M < 16 && !(fast && ahead)) {
            host_check(sched[0] == 8 && sched[1] == M - 8, "M=" + std::to_string(M) + " rollback splits 8+rest");
        }
        for (int fc : {1, 2}) {
            const auto fc_sched = host_pass_schedule(M, 0, fc, fast, ahead);
            host_check(fc_sched.size() == (M == 16 ? 1u : 2u), "M=" + std::to_string(M) + " force_cols pass count");
        }
    }
    // M22/23/24: 16 + tail (6/7/8), where tail hits M8 iff fast && ahead && m8 && force_cols==0.
    for (int M : {22, 23, 24}) {
        const auto sched = host_pass_schedule(M, 0, 0, fast, ahead);
        host_check(sched.size() == 2u && sched[0] == 16 && sched[1] == M - 16, "M=" + std::to_string(M) + " schedule 16+tail");
        const WideKernel tail_k = host_wide_kernel(sched[1], 0, fast, ahead, m8);
        const WideKernel want_tail = (fast && ahead && m8) ? WideKernel::M8 : (fast ? WideKernel::Fast : WideKernel::Base);
        host_check(tail_k == want_tail, "M=" + std::to_string(M) + " tail kernel");
    }
    // Mixed-width {4096, 384, 528}: family 0 merges {4096, 528} while family 1 runs {384} with narrow schedule.
    for (int M : {5, 6, 7, 8, 9, 16, 22, 23, 24, 25, 31}) {
        const auto w_sched = host_pass_schedule(M, 0, 0, fast, ahead);
        const auto n_sched = host_pass_schedule(M, 1, 0, fast, ahead);
        const size_t want_n = (M <= 8 || M == 16) ? 1u : (M <= 24 ? 2u : 3u);
        host_check(n_sched.size() == want_n && !w_sched.empty(), "mixed-width schedule M=" + std::to_string(M));
    }
    return host_failures ? 1 : 0;
}
} // namespace

int main(int argc, char** argv) {
    if (argc == 5 && std::strcmp(argv[1], "--host-env-child") == 0)
        return run_host_env_child(std::strcmp(argv[2], "1") == 0, std::strcmp(argv[3], "1") == 0, std::strcmp(argv[4], "1") == 0);

    // IEEE-754 signed-zero underflow arithmetic models:
    //   1) Wide SimtXmxQ80* pairs (2l, 2l+1): alternating -1, 0 -> each lane gets -1*x + 0*x = -2^-126 -> fma(2^-24, -2^-126, acc) -> -0.0f.
    //   2) Narrow SimtQ80PKpar pairs (l, l+16): 16x(-1), 16x(0) -> each lane gets -1*x + 0*x = -2^-126 -> -0.0f;
    //      whereas alternating -1, 0 pairs (l, l+16)=(-1,-1) -> -2^-149 (non-zero FP32 subnormal 0x80000001).
    {
        const float scale = std::ldexp(1.0f, -24);
        const float x = std::ldexp(1.0f, -126);
        auto sim_block = [&](auto code_fn, bool pair_split16) -> uint32_t {
            float lane0 = 0.0f;
            const float w0 = float(code_fn(0));
            const float w1 = float(code_fn(pair_split16 ? 16 : 1));
            const float both = (w0 * x) + (w1 * x);
            lane0 = std::fma(scale, both, -0.0f);
            uint32_t bits = 0;
            std::memcpy(&bits, &lane0, 4);
            return bits;
        };
        const auto alt_code = [](int i) { return (i & 1) ? 0 : -1; };
        const auto half_code = [](int i) { return i < 16 ? -1 : 0; };
        const uint32_t wide_raw = sim_block(alt_code, /*pair_split16=*/false);
        const uint32_t narrow_raw = sim_block(half_code, /*pair_split16=*/true);
        const uint32_t narrow_alt_subnormal = sim_block(alt_code, /*pair_split16=*/true);
        float wide_f = 0.0f, narrow_f = 0.0f;
        std::memcpy(&wide_f, &wide_raw, 4);
        std::memcpy(&narrow_f, &narrow_raw, 4);
        const float wide_norm = wide_f + 0.0f, narrow_norm = narrow_f + 0.0f;
        uint32_t wide_norm_bits = 0, narrow_norm_bits = 0;
        std::memcpy(&wide_norm_bits, &wide_norm, 4);
        std::memcpy(&narrow_norm_bits, &narrow_norm, 4);
        host_check(wide_raw == 0x80000000u, "wide (2l,2l+1) alternating -1,0 reaches -0.0f before normalization");
        host_check(wide_norm_bits == 0x00000000u, "wide absent-bias +0.0f normalizes -0.0f to +0.0f");
        host_check(narrow_raw == 0x80000000u, "narrow (l,l+16) 16x(-1),16x(0) reaches -0.0f before normalization");
        host_check(narrow_norm_bits == 0x00000000u, "narrow absent-bias +0.0f normalizes -0.0f to +0.0f");
        host_check(narrow_alt_subnormal == 0x80000001u, "narrow (l,l+16) alternating -1,0 stays non-zero subnormal -2^-149");
    }

    char exe_buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    host_check(n > 0, "readlink /proc/self/exe for host M8 rollback matrix");
    if (n > 0) {
        exe_buf[n] = '\0';
        const std::string path = exe_buf;
        struct Cfg { const char* label; int ahead, fast, m8; };
        const Cfg cfgs[] = {
            {"unset defaults (AHEAD=1 FAST=1 M8=1)", -1, -1, -1},
            {"explicit AHEAD=1 FAST=1 M8=1", 1, 1, 1},
            {"rollback M8=0 (AHEAD=1 FAST=1 M8=0)", 1, 1, 0},
            {"explicit M8=1 with AHEAD/FAST unset", -1, -1, 1},
            {"rollback M8=0 with AHEAD/FAST unset", -1, -1, 0},
            {"hierarchy AHEAD=0 overrides M8=1", 0, 1, 1},
            {"hierarchy FAST=0 overrides AHEAD=1 M8=1", 1, 0, 1},
            {"full rollback AHEAD=0 FAST=0 M8=0", 0, 0, 0},
        };
        for (const Cfg& cfg : cfgs) {
            const bool ea = cfg.ahead < 0 || cfg.ahead != 0;
            const bool ef = cfg.fast < 0 || cfg.fast != 0;
            const bool em = cfg.m8 < 0 || cfg.m8 != 0;
            std::vector<std::string> env_strings;
            for (char** e = environ; *e; ++e) {
                const std::string s = *e;
                if (s.rfind("B70_MUSE_Q8P_SIMTXMX_AHEAD=", 0) == 0 ||
                    s.rfind("B70_MUSE_Q8P_SIMTXMX_FAST=", 0) == 0 ||
                    s.rfind("B70_MUSE_Q8P_SIMTXMX_M8=", 0) == 0) continue;
                env_strings.push_back(s);
            }
            if (cfg.ahead >= 0) env_strings.push_back("B70_MUSE_Q8P_SIMTXMX_AHEAD=" + std::to_string(cfg.ahead));
            if (cfg.fast >= 0) env_strings.push_back("B70_MUSE_Q8P_SIMTXMX_FAST=" + std::to_string(cfg.fast));
            if (cfg.m8 >= 0) env_strings.push_back("B70_MUSE_Q8P_SIMTXMX_M8=" + std::to_string(cfg.m8));
            std::vector<char*> envp;
            for (auto& s : env_strings) envp.push_back(s.data());
            envp.push_back(nullptr);
            std::string flag = "--host-env-child", a1 = ea ? "1" : "0", a2 = ef ? "1" : "0", a3 = em ? "1" : "0";
            char* cargv[] = {const_cast<char*>(path.c_str()), flag.data(), a1.data(), a2.data(), a3.data(), nullptr};
            std::fflush(stdout);
            const pid_t pid = ::fork();
            if (pid == 0) {
                ::execve(path.c_str(), cargv, envp.data());
                _exit(127);
            }
            int status = 0;
            pid_t w = -1;
            if (pid > 0) {
                do { w = ::waitpid(pid, &status, 0); } while (w < 0 && errno == EINTR);
            }
            host_check(w == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
                       std::string("host env child: ") + cfg.label);
        }
    }
    std::printf("HOST_MUSE_2D %s checks=%d failures=%d\n", host_failures ? "FAIL" : "PASS", host_checks, host_failures);
    return host_failures ? 1 : 0;
}
#else

#include "../src/models/muse_glimmer_q8p_int8.hpp"
#include "gemv_plan_runtime.hpp"
#include "xe2_ops.hpp"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>
#include <sys/wait.h>
#include <unistd.h>

extern char** environ;

#ifndef Q8P_PART
#define Q8P_PART 7
#endif

namespace kq = b70::muse::kq;
namespace q8 = b70::muse::q8p;
namespace i8 = b70::muse::i8fast;
using namespace b70;

namespace {
int checks = 0, failures = 0;
void check(bool ok, const std::string& what) {
    ++checks;
    if (ok) return;
    if (++failures <= 40) std::printf("FAIL %s\n", what.c_str());
}
void must(bool ok) { if (!ok) throw std::runtime_error("a launcher refused"); }
template <class F>
void parallel(size_t n, F f) {
    const size_t threads = std::clamp<size_t>(std::thread::hardware_concurrency(), 1, 32);
    std::vector<std::thread> pool;
    for (size_t t = 0; t < threads; ++t)
        pool.emplace_back([=] { for (size_t i = t; i < n; i += threads) f(i); });
    for (auto& t : pool) t.join();
}
uint32_t mix(uint32_t v) {
    v = (v ^ (v >> 16)) * 0x7feb352du;
    v = (v ^ (v >> 15)) * 0x846ca68bu;
    return v ^ (v >> 16);
}
float uniform01(uint32_t v) { return (float(mix(v) >> 9) + 0.5f) * 0x1p-23f; }
float normal(uint32_t v) {
    return std::sqrt(-2.0f * std::log(uniform01(v * 2u + 1u))) * std::cos(6.2831853f * uniform01(v * 2u + 0x40000000u));
}
struct Options {
    bool bench = true, sweep = false;
    int rounds = 5;
    std::string only, model, cell;
    bool runs(const char* n) const { return only.empty() || only == n; }
};
int stages = 0;
template <class F>
void stage(const Options& o, const char* what, const F& run) {
    if (!o.runs(what)) return;
    ++stages;
    const auto start = std::chrono::steady_clock::now();
    run();
    std::printf("STAGE %s %.1f s, checks=%d failures=%d\n", what, std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count(), checks, failures);
    std::fflush(stdout);
}

[[maybe_unused]] constexpr size_t kFlush = size_t(128) << 20, kGuard = 1024;
constexpr int kE = 6656, kFf = 19968, kHeads = 4096;
std::string shape(int N, int K, int M) { return "N=" + std::to_string(N) + " K=" + std::to_string(K) + " M=" + std::to_string(M); }

template <class T>
struct Buffer {
    sycl::queue& q;
    T* p;
    size_t n;
    Buffer(sycl::queue& q, size_t n) : q(q), p(sycl::aligned_alloc_device<T>(64, n, q)), n(n) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    Buffer(const Buffer&) = delete;
    ~Buffer() { q.wait(); sycl::free(p, q); }
    void put(const std::vector<T>& v) {
        if (v.size() > n) throw std::logic_error("Buffer::put");
        q.memcpy(p, v.data(), v.size() * sizeof(T)).wait_and_throw();
    }
    std::vector<T> get(size_t count) const {
        std::vector<T> v(count);
        q.memcpy(v.data(), p, count * sizeof(T)).wait_and_throw();
        return v;
    }
};

// Raw blocks. Q8_0: any codes, FP16 scales of both signs. Q6_K: any codes and scales.
std::vector<uint8_t> random_blocks(uint32_t type, int N, int K, uint32_t seed) {
    const size_t bb = ggml_block_bytes(type), blocks = size_t(N) * size_t(K / int(ggml_block_elems(type)));
    std::vector<uint8_t> v(blocks * bb);
    uint8_t* const p = v.data();
    parallel(blocks / 64 + 1, [=](size_t c) {
        for (size_t b = c * 64; b < std::min(blocks, (c + 1) * 64); ++b) {
            const uint32_t s = mix(seed * 0x9e3779b9u + uint32_t(b));
            for (size_t i = 0; i + 2 <= bb; i += 2) {
                const uint16_t w = uint16_t(mix(s + uint32_t(i)) >> 7);
                std::memcpy(p + b * bb + i, &w, 2);
            }
            const uint16_t h = uint16_t(0x0e00u + (mix(s ^ 0x5555u) & 0x0bffu) + (mix(s ^ 0x5555u) & 0x4000u ? 0x8000u : 0u));   // 3.8e-4 .. 4e-3
            std::memcpy(p + b * bb + (type == GGML_Q8_0 ? 0 : 208), &h, 2);
        }
    });
    return v;
}
// kind 0: normal. 1: heavy-tailed like the rows `down` reads, SiLU(g) * u with a few large columns.
std::vector<float> rows(int M, int K, int kind, uint32_t seed) {
    std::vector<float> v(size_t(M) * K);
    float* const p = v.data();
    parallel(size_t(M), [=](size_t m) {
        for (int k = 0; k < K; ++k) {
            const uint32_t i = mix(seed) + uint32_t(m * size_t(K) + k) * 3u;
            float x = normal(i);
            if (kind == 1) {
                const float g = 1.5f * x - 1.0f;
                x = g / (1.0f + std::exp(-g)) * normal(i + 1u);
                if (mix(uint32_t(k) * 77u + 5u) % 1500u == 0) x *= 60.0f;
            }
            p[m * size_t(K) + k] = x;
        }
    });
    return v;
}
bool same_bits(const std::vector<float>& a, const std::vector<float>& b) { return a.size() == b.size() && !std::memcmp(a.data(), b.data(), a.size() * 4); }

// ---- helpers --------------------------------------------------------------------------------------------------------------
double seconds(sycl::queue& q, const std::function<void()>& f) {
    q.wait_and_throw();
    const auto t = std::chrono::steady_clock::now();
    f();
    q.wait_and_throw();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t).count();
}
constexpr size_t kTmp = size_t(64) << 20;
void to_card(sycl::queue& q, const uint8_t* raw, uint8_t* w, int N, int K) {
    static std::vector<uint8_t> stage(size_t(16) << 20);
    q8::upload(q, raw, w, N, K, stage, [](const uint8_t*, size_t) {});
}
kq::Mats one(const uint8_t* w, float* y, int N, uint32_t type = GGML_Q8_0_P) {
    kq::Mats m{.type = type};
    m.add(w, y, N);
    return m;
}
struct Tensor {
    const uint8_t* p = nullptr;
    int N = 0, K = 0;
};
using Tensors = std::vector<std::pair<std::string, Tensor>>;   // Q8_0 ones of the model

// ---- repack ---------------------------------------------------------------------------------------------------------------
#if Q8P_PART & 1
std::vector<uint8_t> planar(const uint8_t* raw, int N, int K) {
    std::vector<uint8_t> v(size_t(N) * K / 32 * 34);
    uint8_t* const out = v.data();
    parallel(size_t(N), [=](size_t n) {
        for (size_t k = 0; k < size_t(K); ++k) out[n * K + k] = raw[(n * K + k) / 32 * 34 + 2 + k % 32];
        for (size_t b = 0; b < size_t(K / 32); ++b)
            for (size_t i = 0; i < 2; ++i) out[size_t(N) * K + (n * (K / 32) + b) * 2 + i] = raw[(n * (K / 32) + b) * 34 + i];
    });
    return v;
}
void repack_tests(sycl::queue& q, const Tensors& model) {
    const auto host = random_blocks(GGML_Q8_0, kFf, kE, 1);
    Buffer<uint8_t> raw(q, host.size()), a(q, host.size()), b(q, host.size());
    raw.put(host);
    std::vector<uint8_t> stage(size_t(16) << 20);
    const auto run = [&](const std::string& what, const uint8_t* src, int N, int K) {
        const size_t bytes = q8::weight_bytes(N, K);
        check(bytes == size_t(N) * ggml_row_bytes(GGML_Q8_0, K) && bytes == size_t(N) * ggml_row_bytes(GGML_Q8_0_P, K), "size " + shape(N, K, 0));
        double t[2] = {1e9, 1e9};
        size_t seen = 0;
        for (int round = 0; round < 3; ++round) {
            seen = 0;
            t[0] = std::min(t[0], seconds(q, [&] { q8::upload(q, src, a.p, N, K, stage, [&](const uint8_t* p, size_t n) { check(p == src + seen, "released in order"); seen += n; }); }));
            t[1] = std::min(t[1], seconds(q, [&] {   // DeviceContext::upload_bytes_staged
                for (size_t at = 0; at < bytes; at += stage.size()) {
                    const size_t n = std::min(stage.size(), bytes - at);
                    std::memcpy(stage.data(), src + at, n);
                    q.memcpy(b.p + at, stage.data(), n).wait();
                }
            }));
        }
        check(seen == bytes, "every raw byte is released " + what);
        check(a.get(bytes) == planar(src, N, K), "repack " + what + " " + shape(N, K, 0));
        launch_repack_q8_0_to_planar(q, b.p, raw.p, N, K);
        check(a.get(bytes) == raw.get(bytes), "repack against the GPU kernel " + what + " " + shape(N, K, 0));
        if (bytes > (size_t(8) << 20))
            std::printf("REPACK %-22s N=%-6d K=%-6d %6.1f MiB  planar %7.2f ms (%5.1f GB/s)  raw copy %7.2f ms (%5.1f GB/s)\n", what.c_str(), N, K,
                        double(bytes) / 1048576, t[0] * 1e3, double(bytes) / t[0] * 1e-9, t[1] * 1e3, double(bytes) / t[1] * 1e-9);
    };
    for (auto [N, K] : {std::pair{kHeads, kE}, {256, kE}, {kE, kHeads}, {kE, kFf}, {64, kE}, {16, 1024}, {1664, kFf}, {48, 33 * 256}}) run("synthetic", host.data(), N, K);
    for (const auto& [name, t] : model) run(name, t.p, t.N, t.K);
    stage.resize(1);   // grows to one row
    run("row by row", host.data(), 64, kE);
    check(q8::eligible(GGML_Q8_0, kHeads, kE) && q8::eligible(GGML_Q8_0, 256, kE) && q8::eligible(GGML_Q8_0, 64, kE) && q8::eligible(GGML_Q8_0, kE, kFf) &&
          !q8::eligible(GGML_Q8_0_P, kHeads, kE) && !q8::eligible(GGML_Q6_K, kHeads, kE) && !q8::eligible(GGML_Q8_0, 24, kE) &&
          !q8::eligible(GGML_Q8_0, 256, 2048) && !q8::eligible(GGML_Q8_0, 4096, 512) && !q8::eligible(GGML_Q8_0, 4096, 6688), "eligible");
}

// ---- exact ----------------------------------------------------------------------------------------------------------------
template <class F>
void rows_as_launch_gemm(int M, F f) {   // the chunks of its loops: f(first row, integral_constant)
    for (int m = 0; m < M;) {
        const int left = M - m, n = left >= 16 ? 16 : std::min(left, 8);
        if (n == 16) f(m, std::integral_constant<int, 16>{});
        else with_rows_1to8(n, [&](auto c) { f(m, c); });
        m += n;
    }
}
// Counts exact kernel submissions emitted through b70::prof_emit() inside try_exact().
thread_local int g_prof_emits = 0;
struct ScopedSubmissionCounter {
    b70::ProfAccum dummy{};
    b70::ProfSubSink prev;
    static void on_emit(b70::ProfAccum&, const char*, sycl::event, double) { ++g_prof_emits; }
    ScopedSubmissionCounter() : prev(b70::prof_sub_sink()) {
        g_prof_emits = 0;
        auto& s = b70::prof_sub_sink();
        s.acc = &dummy;
        s.label = "test_muse_2d";
        s.sub_label = nullptr;
        s.pending_bytes = 0.0;
        s.add = &on_emit;
    }
    ~ScopedSubmissionCounter() { b70::prof_sub_sink() = prev; }
    int count() const noexcept { return g_prof_emits; }
};

int expected_exact_family(int N, int M) {
    static const int kpar_most = std::max(7, env_int("B70_SIMD_WIDE_MAX", 32));
    const bool kpar = dispatch_m(M) <= kpar_most;
    return (!kpar || N > 512) ? 0 : (N > 128 ? 1 : 2);
}

int expected_exact_submissions(int M, int family, int force_cols) {
    int count = 0;
    for (int m0 = 0; m0 < M;) {
        m0 += q8::exact_pass_rows(M - m0, family, force_cols);
        ++count;
    }
    return count;
}

// Exact-sized X (M * K floats) parity of production q8::try_exact() against launch_gemm on the raw Q8_0 rows, plus
// output guard verification and exact submission-count checks so an over-write or wrong family cannot pass silently.
void exact_check_one(sycl::queue& q, const uint8_t* raw_p, const uint8_t* w_p, const float* x_p, Buffer<float>& y_ref, Buffer<float>& z,
                     int N, int K, int M, bool long_rows, int force_cols, const std::string& what) {
    const size_t out = size_t(M) * N;
    q.fill(y_ref.p, -7.0f, y_ref.n);
    if (long_rows) {
        launch_gemm(q, GGML_Q8_0, raw_p, x_p, y_ref.p, N, K, M, nullptr, false, false, false, std::nullopt,
                    b70::kernel_plan::gemv_runtime_plan());
    } else {
        VerifyScope scope(1);
        launch_gemm(q, GGML_Q8_0, raw_p, x_p, y_ref.p, N, K, M, nullptr, false, false, false, std::nullopt,
                    b70::kernel_plan::gemv_runtime_plan());
    }
    const auto want = y_ref.get(out + kGuard);
    const bool ref_tail = std::all_of(want.end() - long(kGuard), want.end(), [](float v) { return v == -7.0f; });
    check(ref_tail, what + " reference guard intact");
    q.fill(z.p, -7.0f, z.n);
    int emitted = 0;
    {
        ScopedSubmissionCounter sc;
        must(q8::try_exact(q, one(w_p, z.p, N), x_p, K, M, long_rows, force_cols));
        emitted = sc.count();
    }
    if (!long_rows) {
        const int fam = expected_exact_family(N, M);
        const int want_subs = expected_exact_submissions(M, fam, force_cols);
        check(emitted == want_subs,
              what + " submission count=" + std::to_string(emitted) + " want=" + std::to_string(want_subs) +
              " family=" + std::to_string(fam));
    }
    const auto got = z.get(out + kGuard);
    check(same_bits(got, want), what + " 0-ULP");
    const bool tail = std::all_of(got.end() - long(kGuard), got.end(), [](float v) { return v == -7.0f; });
    check(tail, what + " output guard intact");
}

// Normal activations with -0.0f spliced in, plus full -0.0f first and last rows (row stride is a multiple of 64 B).
std::vector<float> exact_x_rows(int M, int K, uint32_t seed, size_t& neg_zero_inputs) {
    std::vector<float> v = rows(M, K, 0, seed);
    for (int m = 0; m < M; ++m) {
        for (int k = 0; k < K; ++k)
            if ((k + m) % 5 == 0) v[size_t(m) * K + k] = -0.0f;
        if (m == 0 || m == M - 1)
            for (int k = 0; k < K; ++k) v[size_t(m) * K + k] = -0.0f;
    }
    for (float x : v)
        if (x == 0.0f && std::signbit(x)) ++neg_zero_inputs;
    return v;
}

// Astra P1.3: real production try_exact() (B70_MUSE_KQ_NO_EXACT is NOT defined here) on M = 9..15, 25, 31 with exact M*K
// X buffers, odd K/256 = 5 (K = 1280), -0.0f inputs, family 0/1/2 widths, mixed multi-matrix pointers, force_cols rollback,
// and fresh-process B70_MUSE_Q8P_SIMTXMX_AHEAD / FAST env rollbacks.
void exact_m9_31_inprocess(sycl::queue& q, size_t& neg_zero_inputs) {
    const int ms[] = {9, 10, 11, 12, 13, 14, 15, 25, 31};
    struct Sh { int N, K; };
    const Sh shapes[] = {{4096, 1280}, {528, 1280}, {384, 1280}, {4096, kE}, {512, kE}, {128, kE}};
    int si = 0;
    for (const Sh s : shapes) {
        const auto host = random_blocks(GGML_Q8_0, s.N, s.K, 0x2d00u + uint32_t(si++));
        Buffer<uint8_t> raw(q, host.size()), w(q, host.size());
        q.memcpy(raw.p, host.data(), host.size()).wait_and_throw();
        to_card(q, host.data(), w.p, s.N, s.K);
        for (int M : ms) {
            const auto hx = exact_x_rows(M, s.K, uint32_t(s.N * 131 + M * 17 + s.K), neg_zero_inputs);
            Buffer<float> x_exact(q, hx.size());   // exactly M * K elements
            x_exact.put(hx);
            Buffer<float> y_ref(q, size_t(M) * s.N + kGuard), z(q, size_t(M) * s.N + kGuard);
            const std::string base = "P1.3 " + shape(s.N, s.K, M) + " ";
            exact_check_one(q, raw.p, w.p, x_exact.p, y_ref, z, s.N, s.K, M, false, 0, base + "default");
            for (int fc : {1, 2, 4})
                exact_check_one(q, raw.p, w.p, x_exact.p, y_ref, z, s.N, s.K, M, false, fc, base + "force_cols=" + std::to_string(fc));
            if (s.N == 4096 && s.K == kE)
                exact_check_one(q, raw.p, w.p, x_exact.p, y_ref, z, s.N, s.K, M, true, 0, base + "long_rows");
        }
    }

    // Multi-matrix call with family 0 (4096, 1024) and family 1 (384) mixed at K = 1280: checks per-family chunking and y pointer advance.
    {
        const int ns[3] = {4096, 384, 1024}, K = 1280;
        const size_t sum_n = size_t(ns[0] + ns[1] + ns[2]);
        const size_t at[3] = {0, size_t(ns[0]) * 1360, size_t(ns[0] + ns[1]) * 1360};   // 1360 raw bytes per row at K = 1280
        const size_t total_bytes = sum_n * 1360;
        static_assert(size_t(4096) * 1360 % 64 == 0 && size_t(384) * 1360 % 64 == 0, "64B aligned matrix slices");
        const auto host = random_blocks(GGML_Q8_0, int(sum_n), K, 0x5a17u);
        Buffer<uint8_t> raw(q, total_bytes), w(q, total_bytes);
        q.memcpy(raw.p, host.data(), total_bytes).wait_and_throw();
        for (int i = 0; i < 3; ++i) to_card(q, host.data() + at[i], w.p + at[i], ns[i], K);
        for (int M : ms) {
            const auto hx = exact_x_rows(M, K, uint32_t(9901 + M), neg_zero_inputs);
            Buffer<float> x_exact(q, hx.size());
            x_exact.put(hx);
            Buffer<float> y_ref(q, size_t(M) * sum_n + kGuard), z(q, size_t(M) * sum_n + kGuard);
            q.fill(y_ref.p, -7.0f, y_ref.n);
            {
                VerifyScope scope(1);
                size_t out_off = 0;
                for (int i = 0; i < 3; ++i) {
                    launch_gemm(q, GGML_Q8_0, raw.p + at[i], x_exact.p, y_ref.p + out_off, ns[i], K, M,
                                nullptr, false, false, false, std::nullopt, b70::kernel_plan::gemv_runtime_plan());
                    out_off += size_t(M) * size_t(ns[i]);
                }
            }
            const auto want = y_ref.get(size_t(M) * sum_n + kGuard);
            kq::Mats m{.type = GGML_Q8_0_P};
            size_t out_off = 0;
            for (int i = 0; i < 3; ++i) {
                m.add(w.p + at[i], z.p + out_off, ns[i]);
                out_off += size_t(M) * size_t(ns[i]);
            }
            for (int fc : {0, 1, 2}) {
                q.fill(z.p, -7.0f, z.n);
                must(q8::try_exact(q, m, x_exact.p, K, M, false, fc));
                const auto got = z.get(size_t(M) * sum_n + kGuard);
                const std::string tag = "P1.3 mixed-family " + shape(int(sum_n), K, M) + " cols=" + std::to_string(fc);
                check(same_bits(got, want), tag + " 0-ULP");
                check(std::all_of(got.end() - long(kGuard), got.end(), [](float v) { return v == -7.0f; }), tag + " guard");
            }
        }
    }

    // Negative weights (-1, scale 1.0) with an all -0.0f X: products are +0.0f, summed in the same order in both paths.
    {
        const int N = 512, K = 1280, M = 11;
        std::vector<uint8_t> neg(q8::weight_bytes(N, K));
        for (size_t b = 0; b < neg.size(); b += 34) {
            neg[b] = 0x00; neg[b + 1] = 0x3c;   // FP16 1.0
            std::fill_n(neg.begin() + long(b) + 2, 32, uint8_t(int8_t(-1)));
        }
        Buffer<uint8_t> raw(q, neg.size()), w(q, neg.size());
        raw.put(neg);
        to_card(q, neg.data(), w.p, N, K);
        std::vector<float> hx(size_t(M) * K, -0.0f);
        for (float v : hx)
            if (v == 0.0f && std::signbit(v)) ++neg_zero_inputs;
        Buffer<float> x_exact(q, hx.size());
        x_exact.put(hx);
        Buffer<float> y_ref(q, size_t(M) * N + kGuard), z(q, size_t(M) * N + kGuard);
        exact_check_one(q, raw.p, w.p, x_exact.p, y_ref, z, N, K, M, false, 0, "P1.3 neg-w all -0.0f");
    }

    // Wave-2AA / #685 signed-zero underflow counterexample: scale 0x0001 (2^-24), X = 2^-126 -> every lane FMA
    // rounds -2^-150 to -0.0f, and absent-bias +0.0f normalizes to +0.0f (0x00000000).
    // Wide N > 512 (SimtXmxQ80*) pairs (2l, 2l+1) -> alternating (-1, 0); narrow N <= 512 (SimtQ80PKpar) pairs
    // (l, l+16) -> 16x(-1), 16x(0) so every lane sums (-1*x + 0*x) instead of (-1*x + -1*x) = -2^-149 subnormal.
    // Keep N=512 narrow control (family 1) alongside eligible actual wide N=528 and N=4096 (family 0):
    // M = 6..8 hit SimtXmxQ80M8, 4/5 hit Fast, 9/11/16 hit Col16, 22..24 chunk 16 + tail, and force_cols = 1, 2
    // cover the baseline SimtXmxQ80 rollback configurations.
    for (int N : {512, 528, 4096}) {
        const int K = 1280;
        const int exp_fam = N > 512 ? 0 : 1;
        std::vector<uint8_t> uf(q8::weight_bytes(N, K));
        for (size_t b = 0; b < uf.size(); b += 34) {
            uf[b] = 0x01; uf[b + 1] = 0x00;   // FP16 2^-24
            for (int i = 0; i < 32; ++i) {
                const bool neg_code = (N > 512) ? ((i & 1) == 0) : (i < 16);
                uf[b + 2 + i] = uint8_t(int8_t(neg_code ? -1 : 0));
            }
        }
        Buffer<uint8_t> raw(q, uf.size()), w(q, uf.size());
        raw.put(uf);
        to_card(q, uf.data(), w.p, N, K);
        for (int M : {4, 5, 6, 7, 8, 9, 11, 16, 22, 23, 24}) {
            check(expected_exact_family(N, M) == exp_fam,
                  "W2AA signed-zero family N=" + std::to_string(N) + " M=" + std::to_string(M));
            std::vector<float> hx(size_t(M) * K, std::ldexp(1.0f, -126));
            Buffer<float> x_exact(q, hx.size());
            x_exact.put(hx);
            for (int fc : {0, 1, 2}) {
                Buffer<float> y_ref(q, size_t(M) * N + kGuard), z(q, size_t(M) * N + kGuard);
                const std::string tag = "W2AA signed-zero underflow N=" + std::to_string(N) +
                                        (exp_fam == 0 ? "(wide)" : "(narrow)") + " M=" + std::to_string(M) +
                                        " force_cols=" + std::to_string(fc);
                exact_check_one(q, raw.p, w.p, x_exact.p, y_ref, z, N, K, M, false, fc, tag);
                const auto got = z.get(size_t(M) * N);
                check(same_bits(got, std::vector<float>(size_t(M) * N, 0.0f)), tag + " exact +0.0f bits (0x00000000)");
            }
        }
    }

    // Wave-2AC Astra P1.1 narrow kpar signed-zero underflow counterexample:
    // N = 128 (<= 512) routes narrow kpar, K = 6656 selects SimtQ80PKpar<...,16,...>.
    // FP16 scale 0x0001 (2^-24), 16 codes of -1 followed by 16 codes of 0, X = 2^-126 -> all 16 subgroups reduce to -0.0f;
    // GemvKParKernel adds null bias (+0.0f) so output bits must be +0.0f (0x00000000).
    {
        const int N = 128, K = 6656;
        std::vector<uint8_t> uf(q8::weight_bytes(N, K));
        for (size_t b = 0; b < uf.size(); b += 34) {
            uf[b] = 0x01; uf[b + 1] = 0x00;   // FP16 2^-24
            std::fill_n(uf.begin() + long(b) + 2, 16, uint8_t(int8_t(-1)));
            std::fill_n(uf.begin() + long(b) + 18, 16, uint8_t(0));
        }
        Buffer<uint8_t> raw(q, uf.size()), w(q, uf.size());
        raw.put(uf);
        to_card(q, uf.data(), w.p, N, K);
        for (int M : {1, 2, 4, 8, 16}) {
            std::vector<float> hx(size_t(M) * K, std::ldexp(1.0f, -126));
            Buffer<float> x_exact(q, hx.size());
            x_exact.put(hx);
            Buffer<float> y_ref(q, size_t(M) * N + kGuard), z(q, size_t(M) * N + kGuard);
            const std::string tag = "W2AC narrow kpar16 signed-zero underflow N=" + std::to_string(N) + " K=" + std::to_string(K) +
                                    " M=" + std::to_string(M);
            exact_check_one(q, raw.p, w.p, x_exact.p, y_ref, z, N, K, M, false, 0, tag);
            const auto got = z.get(size_t(M) * N);
            check(same_bits(got, std::vector<float>(size_t(M) * N, 0.0f)), tag + " exact +0.0f bits (0x00000000)");
        }
    }
}

int run_exact_env_child(bool exp_ahead, bool exp_fast, bool exp_m8) {
    try {
        sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); },
                      sycl::property::queue::in_order{});
        check(q8::q8p_simtxmx_ahead() == exp_ahead, "child q8p_simtxmx_ahead matches env");
        check(q8::q8p_simtxmx_fast() == exp_fast, "child q8p_simtxmx_fast matches env");
        check(q8::q8p_simtxmx_m8() == exp_m8, "child q8p_simtxmx_m8 matches env");
        const std::string env_tag = std::string(" AHEAD=") + (exp_ahead ? "1" : "0") +
                                    " FAST=" + (exp_fast ? "1" : "0") + " M8=" + (exp_m8 ? "1" : "0");
        for (int M = 1; M <= 32; ++M) {
            const int expect_rows = (exp_fast && exp_ahead) ? std::min(16, M) : (M >= 16 ? 16 : std::min(8, M));
            check(q8::exact_pass_rows(M, 0, 0) == expect_rows,
                  "child exact_pass_rows M=" + std::to_string(M) + " got=" + std::to_string(q8::exact_pass_rows(M, 0, 0)) +
                  " want=" + std::to_string(expect_rows));
            // Narrow families and forced-column wide paths always chunk 16 or <=8.
            const int expect_narrow = M >= 16 ? 16 : std::min(8, M);
            check(q8::exact_pass_rows(M, 1, 0) == expect_narrow && q8::exact_pass_rows(M, 0, 2) == expect_narrow,
                  "child exact_pass_rows narrow/force_cols M=" + std::to_string(M));
        }
        size_t neg_zero_inputs = 0;
        struct Sh { int N, K; };
        for (const Sh s : {Sh{4096, 1280}, Sh{528, 1280}, Sh{512, 1280}, Sh{384, 1280}, Sh{128, kE}}) {
            const auto host = random_blocks(GGML_Q8_0, s.N, s.K, 0x7c11u + uint32_t(s.N + s.K));
            Buffer<uint8_t> raw(q, host.size()), w(q, host.size());
            q.memcpy(raw.p, host.data(), host.size()).wait_and_throw();
            to_card(q, host.data(), w.p, s.N, s.K);
            for (int M : {5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 22, 23, 24, 25, 31}) {
                const auto hx = exact_x_rows(M, s.K, uint32_t(1234 + M * 7 + s.N), neg_zero_inputs);
                Buffer<float> x_exact(q, hx.size());
                x_exact.put(hx);
                Buffer<float> y_ref(q, size_t(M) * s.N + kGuard), z(q, size_t(M) * s.N + kGuard);
                exact_check_one(q, raw.p, w.p, x_exact.p, y_ref, z, s.N, s.K, M, false, 0,
                                "child " + shape(s.N, s.K, M) + env_tag);
                if (s.N == 528 && (M == 5 || M == 6 || M == 7 || M == 8 || M == 9 || M == 16 || M == 22 || M == 23 || M == 24)) {
                    for (int fc : {1, 2})
                        exact_check_one(q, raw.p, w.p, x_exact.p, y_ref, z, s.N, s.K, M, false, fc,
                                        "child " + shape(s.N, s.K, M) + env_tag + " force_cols=" + std::to_string(fc));
                }
            }
        }
        // Signed-zero underflow check inside every (AHEAD, FAST, M8) child process at N=528 (wide) and N=512 (narrow control).
        for (int N : {512, 528}) {
            const int K = 1280;
            std::vector<uint8_t> uf(q8::weight_bytes(N, K));
            for (size_t b = 0; b < uf.size(); b += 34) {
                uf[b] = 0x01; uf[b + 1] = 0x00;
                for (int i = 0; i < 32; ++i) {
                    const bool neg_code = (N > 512) ? ((i & 1) == 0) : (i < 16);
                    uf[b + 2 + i] = uint8_t(int8_t(neg_code ? -1 : 0));
                }
            }
            Buffer<uint8_t> raw(q, uf.size()), w(q, uf.size());
            raw.put(uf);
            to_card(q, uf.data(), w.p, N, K);
            for (int M : {5, 6, 7, 8, 9, 16, 22, 23, 24}) {
                std::vector<float> hx(size_t(M) * K, std::ldexp(1.0f, -126));
                Buffer<float> x_exact(q, hx.size());
                x_exact.put(hx);
                Buffer<float> y_ref(q, size_t(M) * N + kGuard), z(q, size_t(M) * N + kGuard);
                const std::string tag = "child signed-zero N=" + std::to_string(N) + " M=" + std::to_string(M) + env_tag;
                exact_check_one(q, raw.p, w.p, x_exact.p, y_ref, z, N, K, M, false, 0, tag);
                const auto got = z.get(size_t(M) * N);
                check(same_bits(got, std::vector<float>(size_t(M) * N, 0.0f)), tag + " exact +0.0f bits");
            }
        }
        // Mixed-width multi-matrix call ({4096, 384, 528}, K=1280) checking multi-family submission counts + 0-ULP parity.
        {
            const int ns[3] = {4096, 384, 528}, K = 1280;
            const size_t sum_n = size_t(ns[0] + ns[1] + ns[2]);
            const size_t at[3] = {0, size_t(ns[0]) * 1360, size_t(ns[0] + ns[1]) * 1360};
            const size_t total_bytes = sum_n * 1360;
            const auto host = random_blocks(GGML_Q8_0, int(sum_n), K, 0x6850u);
            Buffer<uint8_t> raw(q, total_bytes), w(q, total_bytes);
            q.memcpy(raw.p, host.data(), total_bytes).wait_and_throw();
            for (int i = 0; i < 3; ++i) to_card(q, host.data() + at[i], w.p + at[i], ns[i], K);
            for (int M : {5, 6, 7, 8, 9, 16, 22, 23, 24}) {
                const auto hx = exact_x_rows(M, K, uint32_t(6850 + M), neg_zero_inputs);
                Buffer<float> x_exact(q, hx.size());
                x_exact.put(hx);
                Buffer<float> y_ref(q, size_t(M) * sum_n + kGuard), z(q, size_t(M) * sum_n + kGuard);
                q.fill(y_ref.p, -7.0f, y_ref.n);
                {
                    VerifyScope scope(1);
                    size_t off = 0;
                    for (int i = 0; i < 3; ++i) {
                        launch_gemm(q, GGML_Q8_0, raw.p + at[i], x_exact.p, y_ref.p + off, ns[i], K, M,
                                    nullptr, false, false, false, std::nullopt, b70::kernel_plan::gemv_runtime_plan());
                        off += size_t(M) * size_t(ns[i]);
                    }
                }
                const auto want = y_ref.get(size_t(M) * sum_n + kGuard);
                kq::Mats m{.type = GGML_Q8_0_P};
                size_t off = 0;
                for (int i = 0; i < 3; ++i) {
                    m.add(w.p + at[i], z.p + off, ns[i]);
                    off += size_t(M) * size_t(ns[i]);
                }
                for (int fc : {0, 2}) {
                    q.fill(z.p, -7.0f, z.n);
                    int emitted = 0;
                    {
                        ScopedSubmissionCounter sc;
                        must(q8::try_exact(q, m, x_exact.p, K, M, false, fc));
                        emitted = sc.count();
                    }
                    const int want_subs = expected_exact_submissions(M, 0, fc) + expected_exact_submissions(M, 1, fc);
                    const auto got = z.get(size_t(M) * sum_n + kGuard);
                    const std::string tag = "child mixed-width M=" + std::to_string(M) + env_tag + " fc=" + std::to_string(fc);
                    check(emitted == want_subs, tag + " submissions=" + std::to_string(emitted) + " want=" + std::to_string(want_subs));
                    check(same_bits(got, want), tag + " 0-ULP");
                    check(std::all_of(got.end() - long(kGuard), got.end(), [](float v) { return v == -7.0f; }), tag + " guard");
                }
            }
        }
        check(neg_zero_inputs > 0, "child -0.0f inputs exercised");
        std::printf("EXACT_ENV_CHILD AHEAD=%d FAST=%d M8=%d neg_zero_inputs=%zu checks=%d failures=%d %s\n", int(exp_ahead), int(exp_fast),
                    int(exp_m8), neg_zero_inputs, checks, failures, failures ? "FAIL" : "PASS");
        std::fflush(stdout);
        return failures ? 1 : 0;
    } catch (const std::exception& e) {
        std::printf("EXACT_ENV_CHILD exception: %s\n", e.what());
        std::fflush(stdout);
        return 2;
    }
}

void exact_env_rollback_matrix() {
    char exe_buf[4096];
    const ssize_t n = ::readlink("/proc/self/exe", exe_buf, sizeof(exe_buf) - 1);
    if (n <= 0) {
        check(false, "readlink /proc/self/exe for exact env rollback matrix");
        return;
    }
    exe_buf[n] = '\0';
    const std::string path = exe_buf;
    struct Cfg { const char* label; int ahead, fast, m8; };   // -1 leaves the variable unset
    const Cfg cfgs[] = {
        {"unset defaults (AHEAD=1 FAST=1 M8=1)", -1, -1, -1},
        {"explicit AHEAD=1 FAST=1 M8=1", 1, 1, 1},
        {"rollback M8=0 (AHEAD=1 FAST=1 M8=0)", 1, 1, 0},
        {"explicit M8=1 with AHEAD/FAST unset", -1, -1, 1},
        {"rollback M8=0 with AHEAD/FAST unset", -1, -1, 0},
        {"hierarchy AHEAD=0 overrides M8=1 (AHEAD=0 FAST=1 M8=1)", 0, 1, 1},
        {"hierarchy FAST=0 overrides AHEAD=1 M8=1 (AHEAD=1 FAST=0 M8=1)", 1, 0, 1},
        {"rollback AHEAD=0 FAST=0 M8=0", 0, 0, 0},
    };
    for (const Cfg& cfg : cfgs) {
        const bool exp_ahead = cfg.ahead < 0 || cfg.ahead != 0;
        const bool exp_fast = cfg.fast < 0 || cfg.fast != 0;
        const bool exp_m8 = cfg.m8 < 0 || cfg.m8 != 0;
        // Prepare envp and argv completely before fork(); the child only calls execve() or _exit().
        std::vector<std::string> env_strings;
        for (char** e = environ; *e; ++e) {
            const std::string s = *e;
            if (s.rfind("B70_MUSE_Q8P_SIMTXMX_AHEAD=", 0) == 0 || s.rfind("B70_MUSE_Q8P_SIMTXMX_FAST=", 0) == 0 ||
                s.rfind("B70_MUSE_Q8P_SIMTXMX_M8=", 0) == 0) continue;
            env_strings.push_back(s);
        }
        const std::string ka = "B70_MUSE_Q8P_SIMTXMX_AHEAD=" + std::to_string(cfg.ahead);
        const std::string kf = "B70_MUSE_Q8P_SIMTXMX_FAST=" + std::to_string(cfg.fast);
        const std::string km = "B70_MUSE_Q8P_SIMTXMX_M8=" + std::to_string(cfg.m8);
        if (cfg.ahead >= 0) env_strings.push_back(ka);
        if (cfg.fast >= 0) env_strings.push_back(kf);
        if (cfg.m8 >= 0) env_strings.push_back(km);
        std::vector<char*> envp;
        for (auto& s : env_strings) envp.push_back(s.data());
        envp.push_back(nullptr);
        std::string a1 = exp_ahead ? "1" : "0", a2 = exp_fast ? "1" : "0", a3 = exp_m8 ? "1" : "0", flag = "--exact-env-child";
        const char* const exe = path.c_str();
        char* cargv[] = {const_cast<char*>(exe), flag.data(), a1.data(), a2.data(), a3.data(), nullptr};
        char* const* const cenvp = envp.data();

        std::fflush(stdout);
        const pid_t pid = ::fork();
        if (pid == 0) {
            ::execve(exe, cargv, cenvp);
            _exit(127);
        }
        if (pid < 0) {
            check(false, std::string("fork failed for ") + cfg.label);
            continue;
        }
        int status = 0;
        pid_t w;
        do { w = ::waitpid(pid, &status, 0); } while (w < 0 && errno == EINTR);
        check(w == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0, std::string("exact env rollback child: ") + cfg.label);
    }
}

void exact_tests(sycl::queue& q, const Tensors& model) {
    const auto host = random_blocks(GGML_Q8_0, kFf, kE, 2);
    Buffer<uint8_t> raw(q, host.size()), w(q, host.size());
    const auto hx = rows(512, kFf, 0, 11);
    Buffer<float> x(q, hx.size());
    x.put(hx);
    size_t cells[4] = {};
    const auto compare = [&](Buffer<float>& z, const std::vector<float>& want, const kq::Mats& m, int K, int M, bool long_rows, int cols, const std::string& what) {
        q.fill(z.p, -7.0f, z.n);
        must(q8::try_exact(q, m, x.p, K, M, long_rows, cols));
        check(same_bits(z.get(want.size()), want), what);
    };
    const auto put = [&](const uint8_t* p, int N, int K) {
        q.memcpy(raw.p, p, q8::weight_bytes(N, K)).wait_and_throw();
        to_card(q, p, w.p, N, K);
    };
    const auto one_shape = [&](const std::string& what, const uint8_t* p, int N, int K) {
        put(p, N, K);
        Buffer<float> y(q, size_t(16) * N + kGuard), z(q, size_t(16) * N + kGuard);
        for (int M = 1; M <= 16; ++M) {
            q.fill(y.p, -7.0f, y.n);
            if (N > 512) rows_as_launch_gemm(M, [&]<int MR>(int m, std::integral_constant<int, MR>) {
                dispatch_gemv_mr<GGML_Q8_0, MR>(q, raw.p, x.p + size_t(m) * K, y.p + size_t(m) * N, N, K);
            });
            else launch_gemv_kpar<GGML_Q8_0>(q, raw.p, x.p, y.p, N, K, M);
            const auto want = y.get(size_t(M) * N + kGuard);
            for (int cols : {0, 1, 2, 4}) {
                compare(z, want, one(w.p, z.p, N), K, M, false, cols, "exact " + what + " " + shape(N, K, M) + " cols=" + std::to_string(cols));
                ++cells[N > 512 ? 0 : 1];
            }
            // Through launch_gemm: verification at every M, and decode chunks below 8 rows.
            for (int verify : {1, 0}) {
                if (!verify && M >= 8) continue;
                q.fill(y.p, -7.0f, y.n);
                VerifyScope scope(verify);
                launch_gemm(q, GGML_Q8_0, raw.p, x.p, y.p, N, K, M, nullptr, false, false, false, std::nullopt,
                            b70::kernel_plan::gemv_runtime_plan());
                const auto whole = y.get(size_t(M) * N + kGuard);
                check(same_bits(whole, want), "launch_gemm takes this kernel " + shape(N, K, M));
                compare(z, whole, one(w.p, z.p, N), K, M, false, 0, "exact against launch_gemm " + what + " " + shape(N, K, M));
                ++cells[2];
            }
        }
    };
    for (auto [N, K] : {std::pair{kHeads, kE}, {kE, kHeads}, {kE, kFf}, {1024, kE}, {528, kE}, {256, kE}, {512, kE}, {128, kE}, {64, kE}, {16, 9 * 256}}) one_shape("synthetic", host.data(), N, K);
    for (const auto& [name, t] : model) one_shape(name, t.p, t.N, t.K);

    // Prompt chunks: launch_gemm on both layouts.
    for (auto [N, K] : {std::pair{kHeads, kE}, {256, kE}, {kE, kHeads}, {kE, kFf}, {2048, kE}, {1664, kFf}, {128, kE}, {64, kE}}) {
        put(host.data(), N, K);
        Buffer<float> y(q, size_t(512) * N + kGuard), z(q, size_t(512) * N + kGuard);
        for (int M : {8, 9, 16, 17, 31, 32, 33, 100, 256, 512}) {
            q.fill(y.p, -7.0f, y.n);
            launch_gemm(q, GGML_Q8_0, raw.p, x.p, y.p, N, K, M);
            compare(z, y.get(size_t(M) * N + kGuard), one(w.p, z.p, N), K, M, true, 0, "exact prefill " + shape(N, K, M));
            ++cells[3];
        }
    }
    // Q, K, V and gate in one call, wide and narrow ones mixed, against single matrices.
    {
        const int n[4] = {kHeads, 256, 64, 1024}, K = kE;
        std::vector<size_t> at;
        size_t bytes = 0;
        for (int v : n) at.push_back(bytes), to_card(q, host.data() + bytes, w.p + bytes, v, K), bytes += q8::weight_bytes(v, K);
        Buffer<float> y(q, size_t(48) * 5440), z(q, size_t(48) * 5440);
        for (int M : {1, 2, 3, 5, 8, 11, 16, 17, 33, 48}) {
            VerifyScope scope;
            q.fill(y.p, -7.0f, y.n), q.fill(z.p, -7.0f, z.n);
            kq::Mats m{.type = GGML_Q8_0_P};
            size_t out = 0;
            for (int i = 0; i < 4; ++i) {
                must(q8::try_exact(q, one(w.p + at[i], y.p + out, n[i]), x.p, K, M, false));
                m.add(w.p + at[i], z.p + out, n[i]);
                out += size_t(M) * n[i];
            }
            must(q8::try_exact(q, m, x.p, K, M, false));
            check(same_bits(z.get(z.n), y.get(y.n)), "exact four matrices M=" + std::to_string(M));
        }
        VerifyScope scope;
        check(!q8::try_exact(q, one(w.p, z.p, kHeads), x.p, K, 16, true) && !q8::try_exact(q, one(w.p, z.p, 24), x.p, K, 1, false) &&
              !q8::try_exact(q, one(w.p, z.p, 256, GGML_Q8_0), x.p, K, 1, false) && !q8::try_exact(q, one(w.p, z.p, 256), x.p, 512, 1, false) &&
              !q8::try_exact(q, one(w.p, z.p, 256), x.p + 1, K, 1, false), "exact refuses");
    }
    // Rows of zeros of either sign, mixed signs, and a non-power-of-2 FMA trap (w0=3, x0=1+2^-23).
    {
        const int K = kE;
        std::vector<uint8_t> pos(q8::weight_bytes(kHeads, K));
        for (size_t b = 0; b < pos.size(); b += 34) { pos[b + 1] = 0x10; std::fill_n(pos.begin() + long(b) + 2, 32, uint8_t(1)); }
        for (int N : {64, 128, 256, kHeads}) {
            for (float zv : {-0.0f, +0.0f}) {
                x.put(std::vector<float>(size_t(2) * K, zv));
                put(pos.data(), N, K);
                Buffer<float> y(q, size_t(2) * N), z(q, size_t(2) * N);
                VerifyScope scope;
                launch_gemm(q, GGML_Q8_0, raw.p, x.p, y.p, N, K, 2, nullptr, false, false, false, std::nullopt,
                            b70::kernel_plan::gemv_runtime_plan());
                compare(z, y.get(y.n), one(w.p, z.p, N), K, 2, false, 0, "exact signed zeros N=" + std::to_string(N));
            }
        }
        // Negative weights with +0.0f and FMA-sensitive rounding vector
        std::vector<uint8_t> neg(q8::weight_bytes(128, K));
        for (size_t b = 0; b < neg.size(); b += 34) { neg[b + 1] = 0x3c; std::fill_n(neg.begin() + long(b) + 2, 32, uint8_t(int8_t(-1))); }
        x.put(std::vector<float>(size_t(2) * K, +0.0f));
        put(neg.data(), 128, K);
        {
            Buffer<float> y(q, size_t(2) * 128), z(q, size_t(2) * 128);
            VerifyScope scope;
            launch_gemm(q, GGML_Q8_0, raw.p, x.p, y.p, 128, K, 2, nullptr, false, false, false, std::nullopt,
                        b70::kernel_plan::gemv_runtime_plan());
            compare(z, y.get(y.n), one(w.p, z.p, 128), K, 2, false, 0, "exact neg-w +0.0f");
        }
        std::vector<uint8_t> fma_w(q8::weight_bytes(kHeads, K));
        for (size_t b = 0; b < fma_w.size(); b += 34) {
            fma_w[b + 1] = 0x3c;   // 1.0
            for (int i = 0; i < 32; ++i) {
                const bool flip = ((i & 1) && i < 16) || (!(i & 1) && i >= 16);
                fma_w[b + 2 + i] = uint8_t(int8_t(flip ? 3 : -3));   // pairs (-3, +3) for both lane=2l/2l+1 and lane=l/l+16
            }
        }
        std::vector<float> fma_x(size_t(2) * K, std::ldexp(1.0f, 0) + std::ldexp(1.0f, -23));
        x.put(fma_x);
        for (int N : {128, 256, kHeads}) {
            put(fma_w.data(), N, K);
            Buffer<float> y(q, size_t(2) * N), z(q, size_t(2) * N);
            VerifyScope scope;
            launch_gemm(q, GGML_Q8_0, raw.p, x.p, y.p, N, K, 2, nullptr, false, false, false, std::nullopt,
                        b70::kernel_plan::gemv_runtime_plan());
            compare(z, y.get(y.n), one(w.p, z.p, N), K, 2, false, 0, "exact fma trap N=" + std::to_string(N));
        }
    }
    // Astra P1.3: production try_exact() at M=9..15, 25, 31 with exact M*K X buffers, K=1280, -0.0f and env/force_cols rollbacks.
    size_t neg_zero_inputs = 0;
    exact_m9_31_inprocess(q, neg_zero_inputs);
    exact_env_rollback_matrix();
    check(neg_zero_inputs > 0, "signed -0.0f inputs were fed to try_exact");
    std::printf("NUM  exact: SimtXmxQ80 / GemvMRKernel %zu, SimtQ80PKpar / launch_gemv_kpar %zu, launch_gemm %zu, prefill Q8_0_P / Q8_0 %zu cells, neg_zero_inputs=%zu, 0-ULP: %s\n",
                cells[0], cells[1], cells[2], cells[3], neg_zero_inputs, failures ? "see FAIL" : "yes");
}

#endif

#if Q8P_PART & 2
// ---- accuracy -------------------------------------------------------------------------------------------------------------
// FP64 y = x . W^T for some columns: [M][columns]
std::vector<double> reference(uint32_t type, const uint8_t* raw, const std::vector<int>& cols, int K, const std::vector<float>& x, int M) {
    std::vector<double> out(size_t(M) * cols.size());
    double* const o = out.data();
    const float* const xs = x.data();
    const int* const c = cols.data();
    const size_t C = cols.size();
    parallel(C, [=](size_t i) {
        std::vector<float> w(K);
        dequant_row(type, raw + size_t(c[i]) * ggml_row_bytes(type, K), w.data(), K);
        for (int m = 0; m < M; ++m) {
            double s = 0;
            for (int k = 0; k < K; ++k) s += double(w[k]) * xs[size_t(m) * K + k];
            o[size_t(m) * C + i] = s;
        }
    });
    return out;
}
struct Error {
    double all, worst;   // relative L2 over all rows, and of the worst row
};
Error error_of(const std::vector<float>& got, const std::vector<int>& cols, int N, const std::vector<double>& want, int M) {
    double num = 0, den = 0, worst = 0;
    for (int m = 0; m < M; ++m) {
        double a = 0, b = 0;
        for (size_t i = 0; i < cols.size(); ++i) {
            const double w = want[size_t(m) * cols.size() + i], d = got[size_t(m) * N + cols[i]] - w;
            a += d * d, b += w * w;
        }
        if (!std::isfinite(a)) return {INFINITY, INFINITY};
        num += a, den += b;
        worst = std::max(worst, std::sqrt(a / std::max(b, 1e-300)));
    }
    return {std::sqrt(num / std::max(den, 1e-300)), worst};
}
std::vector<int> columns(int N) {
    std::vector<int> c;
    for (int i = 0; i < std::min(N, 32); ++i) c.push_back(i);
    for (int i = 0; i < 64 && N > 128; ++i) c.push_back(32 + int(mix(uint32_t(i) + 9u) % uint32_t(N - 64)));
    for (int i = std::max(32, N - 32); i < N; ++i) c.push_back(i);
    std::sort(c.begin(), c.end());
    c.erase(std::unique(c.begin(), c.end()), c.end());
    return c;
}

void accuracy(sycl::queue& q, const uint8_t* host, int N, int K, const std::string& what, int kind, double limit) {
    Buffer<uint8_t> w(q, q8::weight_bytes(N, K)), scratch(q, i8::prefill_packed_bytes(K));
    to_card(q, host, w.p, N, K);
    const auto hx = rows(512, K, kind, 23);
    Buffer<float> x(q, hx.size()), y(q, size_t(512) * N + kGuard);
    x.put(hx);
    const auto cols = columns(N);
    const auto want = reference(GGML_Q8_0, host, cols, K, hx, 512);
    std::string line;
    for (int M : {2, 4, 7, 16, 17, 32, 33, 64, 100, 128, 256, 512}) {
        q.fill(y.p, -7.0f, y.n);
        must(q8::try_int8(q, one(w.p, y.p, N), x.p, scratch.p, scratch.n, K, M, false));
        const auto got = y.get(size_t(M) * N + kGuard);
        const Error e = error_of(got, cols, N, want, M);
        const bool tail = std::all_of(got.end() - long(kGuard), got.end(), [](float v) { return v == -7.0f; });
        const bool all = std::all_of(got.begin(), got.end() - long(kGuard), [](float v) { return std::isfinite(v) && v != -7.0f; });
        check(e.all < limit && e.worst < 3 * limit && tail && all, "int8 " + what + " " + shape(N, K, M) + " error " + std::to_string(e.all) + " worst " + std::to_string(e.worst));
        if (M == 2 || M == 16 || M == 32 || M == 64 || M == 256 || M == 512) {
            char s[64];
            std::snprintf(s, sizeof s, " M%d:%.2e", M, e.all);
            line += s;
        }
    }
    // The exact kernels against the same FP64 sums, for scale (skip shapes excluded by try_exact).
    double exact_err = 0.0;
    if (!(N <= 256 && K <= 2048)) {
        must(q8::try_exact(q, one(w.p, y.p, N), x.p, K, 16, false));
        const Error e = error_of(y.get(size_t(16) * N), cols, N, want, 16);
        check(e.all < 1e-5, "exact against FP64 " + what);
        exact_err = e.all;
    }
    std::printf("NUM  int8 %-22s N=%-5d K=%-6d %-6s%s  exact %.1e\n", what.c_str(), N, K, kind ? "heavy" : "normal", line.c_str(), exact_err);
    std::fflush(stdout);
}
void int8_bits(sycl::queue& q) {
    const int N = kHeads, W = 2 * kHeads + 512, K = kE, n[4] = {kHeads, 256, 256, kHeads};
    const auto host = random_blocks(GGML_Q8_0, W, K, 5), host6 = random_blocks(GGML_Q6_K, N, K, 6);
    Buffer<uint8_t> w(q, host.size()), w6(q, host6.size()), tmp(q, kTmp), scratch(q, i8::prefill_packed_bytes(K));
    size_t at[4] = {}, bytes = 0;
    for (int i = 0; i < 4; ++i) at[i] = bytes, to_card(q, host.data() + bytes, w.p + bytes, n[i], K), bytes += q8::weight_bytes(n[i], K);
    w6.put(host6);
    must(kq::repack(q, GGML_Q6_K, w6.p, N, K, tmp.p, kTmp));
    const auto hx = rows(512, K, 0, 29);
    Buffer<float> x(q, hx.size()), y(q, size_t(512) * W), z(q, size_t(512) * W);
    x.put(hx);
    const auto single = [&](float* out, int M, bool same, int ks = 0) { must(q8::try_int8(q, one(w.p, out, N), x.p, scratch.p, scratch.n, K, M, same, ks)); };
    // Row-bit invariance within each WK regime (Wave-2J B70_MUSE_Q8P_QKV_KS1 routes M <= 16 to WK = 1 and
    // M = 17..32 to WK = split_ks(N, K) = 4, which intentionally sums the 26 K-tiles in a different FP32 order:
    // relL2 ~ 1e-7, not bit-identical). Verify exact bit identity within M <= 16 (default WK = 1), within
    // M = 17..32 (default WK = 4), across all M = 2..31 under a fixed WK = split_ks(N, K), and tight FP32
    // agreement across the M = 16 vs M = 32 WK transition.
    single(y.p, 32, false);
    const auto want32 = y.get(size_t(32) * N);
    single(y.p, 16, false);
    const auto want16 = y.get(size_t(16) * N);
    for (int M : {2, 3, 8, 9, 16}) {
        single(z.p, M, false);
        const auto got = z.get(size_t(M) * N);
        check(!std::memcmp(got.data(), want16.data(), got.size() * 4), "int8 row bits (M<=16) " + shape(N, K, M));
    }
    for (int M : {17, 24, 31}) {
        single(z.p, M, false);
        const auto got = z.get(size_t(M) * N);
        check(!std::memcmp(got.data(), want32.data(), got.size() * 4), "int8 row bits (M>16) " + shape(N, K, M));
    }
    {
        double num = 0.0, den = 0.0;
        for (size_t i = 0; i < want16.size(); ++i) {
            const double d = double(want16[i]) - double(want32[i]);
            num += d * d;
            den += double(want32[i]) * double(want32[i]);
        }
        const double rel = std::sqrt(num / std::max(den, 1e-300));
        check(std::isfinite(rel) && rel < 1e-5,
              "int8 WK=1 vs WK=4 cross-regime relL2=" + std::to_string(rel) + " " + shape(N, K, 16));
    }
    {
        const int fixed_ks = q8::split_ks(N, K);
        single(y.p, 32, false, fixed_ks);
        const auto want_fixed = y.get(size_t(32) * N);
        for (int M : {2, 3, 8, 9, 16, 17, 24, 31}) {
            single(z.p, M, false, fixed_ks);
            const auto got = z.get(size_t(M) * N);
            check(!std::memcmp(got.data(), want_fixed.data(), got.size() * 4),
                  "int8 row bits (fixed ks=" + std::to_string(fixed_ks) + ") " + shape(N, K, M));
        }
    }
    for (int M : {2, 5, 16, 32, 33, 64, 129, 256, 257, 512}) {
        // One launch for four matrices, and the rounded rows once for all, against single launches with the same split.
        const int ks = q8::split_ks(W, K);
        kq::Mats m{.type = GGML_Q8_0_P};
        size_t out = 0;
        q.fill(y.p, -7.0f, y.n), q.fill(z.p, -7.0f, z.n);
        for (int i = 0; i < 4; ++i) {
            must(q8::try_int8(q, one(w.p + at[i], y.p + out, n[i]), x.p, scratch.p, scratch.n, K, M, i > 0, ks));
            m.add(w.p + at[i], z.p + out, n[i]);
            out += size_t(M) * n[i];
        }
        must(q8::try_int8(q, m, x.p, scratch.p, scratch.n, K, M, false));
        check(same_bits(z.get(z.n), y.get(y.n)), "int8 four matrices M=" + std::to_string(M));
        // Q8_0_P Q / K / V, then a Q6_K gate on the same rounded rows, and the other way round.
        const size_t gate = size_t(M) * (kHeads + 512);
        q.fill(y.p, -7.0f, y.n), q.fill(z.p, -7.0f, z.n);
        const auto qkv = [&](float* base, bool same) {
            kq::Mats v{.type = GGML_Q8_0_P};
            v.add(w.p, base, kHeads), v.add(w.p + at[1], base + size_t(M) * kHeads, 256), v.add(w.p + at[2], base + size_t(M) * (kHeads + 256), 256);
            must(q8::try_int8(q, v, x.p, scratch.p, scratch.n, K, M, same));
        };
        const auto gate6 = [&](float* base, bool same) { must(kq::try_int8(q, one(w6.p, base + gate, N, GGML_Q6_K), x.p, scratch.p, scratch.n, K, M, false, same)); };
        qkv(y.p, false), gate6(y.p, false);
        const auto apart = y.get(y.n);
        qkv(z.p, false);
        const auto before = scratch.get(kq::scratch_bytes(M, K));
        gate6(z.p, true);
        check(same_bits(z.get(z.n), apart), "one QuantKernel for Q8_0_P and Q6_K M=" + std::to_string(M));
        check(scratch.get(before.size()) == before, "the GEMMs leave the rounded rows alone M=" + std::to_string(M));
        q.fill(z.p, -7.0f, z.n);
        gate6(z.p, false), qkv(z.p, true);
        check(same_bits(z.get(z.n), apart), "one QuantKernel for Q6_K and Q8_0_P M=" + std::to_string(M));
    }
    // Also verify Q8_0_P + Q5_K sharing one QuantKernel.
    {
        const auto host5 = random_blocks(GGML_Q5_K, N, K, 12);
        Buffer<uint8_t> w5(q, host5.size());
        w5.put(host5);
        must(kq::repack(q, GGML_Q5_K, w5.p, N, K, tmp.p, kTmp));
        for (int M : {5, 32, 256}) {
            const size_t gate = size_t(M) * (kHeads + 512);
            q.fill(y.p, -7.0f, y.n), q.fill(z.p, -7.0f, z.n);
            const auto qkv = [&](float* base, bool same) {
                kq::Mats v{.type = GGML_Q8_0_P};
                v.add(w.p, base, kHeads), v.add(w.p + at[1], base + size_t(M) * kHeads, 256), v.add(w.p + at[2], base + size_t(M) * (kHeads + 256), 256);
                must(q8::try_int8(q, v, x.p, scratch.p, scratch.n, K, M, same));
            };
            const auto gate5 = [&](float* base, bool same) { must(kq::try_int8(q, one(w5.p, base + gate, N, GGML_Q5_K), x.p, scratch.p, scratch.n, K, M, false, same)); };
            qkv(y.p, false), gate5(y.p, false);
            const auto apart = y.get(y.n);
            qkv(z.p, false), gate5(z.p, true);
            check(same_bits(z.get(z.n), apart), "one QuantKernel for Q8_0_P and Q5_K M=" + std::to_string(M));
        }
    }
    // NaN and Inf reach the output of their own rows only; a zero row gives zeros.
    auto bad = hx;
    bad[size_t(1) * K + 300] = NAN, bad[size_t(3) * K + 6000] = INFINITY;
    std::fill_n(bad.begin() + 5L * K, K, 0.0f);
    x.put(bad);
    for (int M : {16, 31, 64, 256, 512}) {
        single(y.p, M, false);
        const auto got = y.get(size_t(M) * N);
        bool ok = true;
        for (int m = 0; m < M; ++m)
            for (int c = 0; c < N; ++c) {
                const float v = got[size_t(m) * N + c];
                ok = ok && (m == 1 || m == 3 ? std::isnan(v) : m == 5 ? v == 0.0f : std::isfinite(v));
            }
        check(ok, "int8 NaN, Inf and zero rows " + shape(N, K, M));
    }
    const auto m = one(w.p, y.p, N);
    check(!q8::try_int8(q, m, x.p, scratch.p, kq::scratch_bytes(16, K) - 1, K, 16, false) && !q8::try_int8(q, m, x.p, scratch.p, scratch.n, K, 1, false) &&
          !q8::try_int8(q, m, x.p, scratch.p, scratch.n, K, 513, false) && !q8::try_int8(q, m, x.p, y.p, scratch.n, K, 16, false) &&
          !q8::try_int8(q, m, reinterpret_cast<const float*>(scratch.p), scratch.p, scratch.n, K, 16, false) &&
          !q8::try_int8(q, m, x.p, scratch.p, scratch.n, 512, 16, false) &&
          !q8::try_int8(q, one(w.p, y.p, 24), x.p, scratch.p, scratch.n, K, 16, false) &&
          !q8::try_int8(q, one(w.p, y.p, N, GGML_Q6_K), x.p, scratch.p, scratch.n, K, 16, false) &&
          !q8::try_int8(q, one(w.p, y.p, 48), x.p, scratch.p, scratch.n, K, 64, false), "int8 refuses");
}

#endif

#if Q8P_PART & 4
// ---- bench ----------------------------------------------------------------------------------------------------------------
struct Arm {
    std::string name;
    std::function<void(int layer)> run;
};
// Median microseconds per arm and layer, in the order 1 2 .. n n .. 2 1, L2 flushed before each. The first round warms up.
void bench(sycl::queue& q, uint8_t* flush, const std::string& cell, const std::vector<Arm>& arms, int layers, size_t bytes, int rounds) {
    const int n = int(arms.size());
    std::vector<std::vector<double>> t(n);
    for (int round = -1; round < rounds; ++round)
        for (int i = 0; i < 2 * n; ++i) {
            const int a = i < n ? i : 2 * n - 1 - i;
            q.memset(flush, 0x5a ^ (i & 63), kFlush).wait_and_throw();
            const auto start = std::chrono::steady_clock::now();
            for (int l = 0; l < layers; ++l) arms[a].run(l);
            q.wait_and_throw();
            if (round >= 0) t[a].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count() / layers);
        }
    double first = 0;
    for (int a = 0; a < n; ++a) {
        auto& v = t[a];
        std::sort(v.begin(), v.end());
        const double us = (v[(v.size() - 1) / 2] + v[v.size() / 2]) / 2;
        if (!a) first = us;
        std::printf("BENCH %-24s %-20s %9.1f us %7.1f GB/s  x%.3f\n", cell.c_str(), arms[a].name.c_str(), us, double(bytes) / us * 1e-3, first / us);
    }
    std::fflush(stdout);
}
struct Cell {
    const char* what;
    int n[4], count, K;
    bool gate6;   // the last matrix is Q6_K
};
void benches(sycl::queue& q, const Options& o) {
    Buffer<uint8_t> flush(q, kFlush), raw(q, size_t(1200) << 20), w(q, raw.n), tmp(q, kTmp), scratch(q, i8::prefill_packed_bytes(kFf));
    const auto host = random_blocks(GGML_Q8_0, kFf, kE, 7), host6 = random_blocks(GGML_Q6_K, kHeads, kE, 8);
    const auto hx = rows(512, kFf, 0, 41);
    Buffer<float> x(q, hx.size()), y(q, size_t(512) * (2 * kHeads + 512));
    x.put(hx);
    const Cell cells[] = {{"qkv", {kHeads, 256, 256}, 3, kE, false}, {"attn_gate", {kHeads}, 1, kE, false}, {"wo", {kE}, 1, kHeads, false}, {"down", {kE}, 1, kFf, false},
                          {"qkv+gate", {kHeads, 256, 256, kHeads}, 4, kE, false}, {"qkv+gate_q6k", {kHeads, 256, 256, kHeads}, 4, kE, true}, {"k+v", {256, 256}, 2, kE, false}};
    for (const Cell& c : cells) {
        if (!o.cell.empty() && o.cell != c.what) continue;
        size_t at[4] = {}, bytes = 0;
        const int count8 = c.count - c.gate6;
        for (int i = 0; i < c.count; ++i) at[i] = bytes, bytes += i < count8 ? q8::weight_bytes(c.n[i], c.K) : kq::weight_bytes(GGML_Q6_K, c.n[i], c.K);
        const size_t step = (bytes + 4095) / 4096 * 4096;
        const int most = int(std::min<size_t>(raw.n / step, 24));
        for (int l = 0; l < most; ++l)
            for (int i = 0; i < c.count; ++i) {
                uint8_t *const r = raw.p + l * step + at[i], *const p = w.p + l * step + at[i];
                if (i < count8) {
                    q.memcpy(r, host.data(), q8::weight_bytes(c.n[i], c.K));
                    launch_repack_q8_0_to_planar(q, r, p, c.n[i], c.K);
                } else {
                    q.memcpy(p, host6.data(), kq::weight_bytes(GGML_Q6_K, c.n[i], c.K));
                    must(kq::repack(q, GGML_Q6_K, p, c.n[i], c.K, tmp.p, kTmp));
                }
            }
        q.wait_and_throw();
        for (int M : {1, 2, 3, 4, 5, 6, 8, 16, 32, 64, 128, 256, 512}) {
            const int layers = std::clamp(most, 1, M > 128 ? 4 : M > 32 ? 8 : 24);
            size_t out[4] = {};
            for (int i = 1; i < c.count; ++i) out[i] = out[i - 1] + size_t(M) * c.n[i - 1];
            const auto mats = [&](int l) {
                kq::Mats m{.type = GGML_Q8_0_P};
                for (int i = 0; i < count8; ++i) m.add(w.p + l * step + at[i], y.p + out[i], c.n[i]);
                return m;
            };
            const auto last6 = [&](int l) { return one(w.p + l * step + at[3], y.p + out[3], c.n[3], GGML_Q6_K); };
            const auto rounded6 = [&](int l, bool same) { must(kq::try_int8(q, last6(l), x.p, scratch.p, scratch.n, c.K, M, false, same)); };
            const auto exact6 = [&](int l, bool long_rows) { must(kq::try_exact(q, last6(l), x.p, c.K, M, long_rows)); };
            std::vector<Arm> arms;
            const auto raw8 = [&](int l) {
                const auto plan = b70::kernel_plan::gemv_runtime_plan();
                for (int i = 0; i < count8; ++i)
                    launch_gemm(q, GGML_Q8_0, raw.p + l * step + at[i], x.p, y.p + out[i], c.n[i], c.K, M,
                                nullptr, false, false, false, std::nullopt, plan);
            };
            if (M <= 32) arms.push_back({"raw verify", [&](int l) { VerifyScope s; raw8(l); if (c.gate6) { if (M >= 5) rounded6(l, false); else exact6(l, false); } }});
            if (M >= 8) arms.push_back({"raw XMX", [&](int l) { raw8(l); if (c.gate6) rounded6(l, false); }});
            if (M <= 16) arms.push_back({"exact", [&](int l) { VerifyScope s; must(q8::try_exact(q, mats(l), x.p, c.K, M, false)); if (c.gate6) exact6(l, false); }});
            if (M <= 16 && o.sweep)
                for (int cols : {1, 2, 4})
                    if (cols * M <= 32) arms.push_back({"exact cols=" + std::to_string(cols), [&, cols](int l) { VerifyScope s; must(q8::try_exact(q, mats(l), x.p, c.K, M, false, cols)); }});
            if (M >= 8) arms.push_back({"exact prefill", [&](int l) { must(q8::try_exact(q, mats(l), x.p, c.K, M, true)); if (c.gate6) exact6(l, true); }});
            if (M >= 2) arms.push_back({"int8", [&](int l) { must(q8::try_int8(q, mats(l), x.p, scratch.p, scratch.n, c.K, M, false)); if (c.gate6) rounded6(l, true); }});
            if (M >= 2 && M <= 32 && o.sweep)
                for (int ks : {1, 2, 4, 8})
                    arms.push_back({"int8 WK=" + std::to_string(ks), [&, ks](int l) { must(q8::try_int8(q, mats(l), x.p, scratch.p, scratch.n, c.K, M, false, ks)); }});
            bench(q, flush.p, std::string(c.what) + " M=" + std::to_string(M), arms, layers, bytes, o.rounds);
        }
    }
}

#endif

void device_tests(const Options& o) {
    sycl::queue q(sycl::gpu_selector_v, [](sycl::exception_list l) { for (auto& e : l) std::rethrow_exception(e); }, sycl::property::queue::in_order{});
    const auto name = q.get_device().get_info<sycl::info::device::name>();
    std::printf("DEV %s driver %s\n", name.c_str(), q.get_device().get_info<sycl::info::device::driver_version>().c_str());
    check(name.find("B70") != std::string::npos, "expected an Arc Pro B70, got " + name);
    std::unique_ptr<GGUFFile> file;
    Tensors model;
    if (!o.model.empty()) {
        file = std::make_unique<GGUFFile>(o.model);
        for (const char* n : {"blk.0.attn_q.weight", "blk.0.attn_k.weight", "blk.0.attn_v.weight", "blk.20.attn_gate.weight", "blk.8.attn_output.weight", "blk.20.ffn_down.weight", "blk.23.ffn_down.weight"}) {
            const TensorInfo* t = file->find(n);
            const bool ok = t && t->type == GGML_Q8_0 && q8::eligible(t->type, int(t->ne[1]), int(t->ne[0]));
            check(ok, std::string(n) + " is an eligible Q8_0 matrix");
            if (ok) model.push_back({std::string(n).substr(0, std::strlen(n) - 7), {t->host_ptr, int(t->ne[1]), int(t->ne[0])}});
        }
    }
#if Q8P_PART & 1
    stage(o, "repack", [&] { repack_tests(q, model); });
    stage(o, "exact", [&] { exact_tests(q, model); });
#endif
#if Q8P_PART & 2
    stage(o, "accuracy", [&] {
        int8_bits(q);
        for (auto [N, K, kind] : {std::tuple{kHeads, kE, 0}, {256, kE, 0}, {kE, kHeads, 0}, {kE, kFf, 0}, {kE, kFf, 1}, {128, kE, 0}, {1664, kFf, 1}, {64, 1024, 0}, {64, 33 * 256, 0}})
            accuracy(q, random_blocks(GGML_Q8_0, N, K, 3).data(), N, K, "synthetic", kind, kind ? 0.04 : 0.02);
        for (const auto& [n, t] : model) accuracy(q, t.p, t.N, t.K, n, t.K == kFf, t.K == kFf ? 0.04 : 0.02);
    });
#endif
#if Q8P_PART & 4
    if (o.bench) stage(o, "bench", [&] { benches(q, o); });
#endif
}
} // namespace

int main(int argc, char** argv) {
#if Q8P_PART & 1
    if (argc == 5 && std::string(argv[1]) == "--exact-env-child")
        return run_exact_env_child(std::strcmp(argv[2], "1") == 0, std::strcmp(argv[3], "1") == 0, std::strcmp(argv[4], "1") == 0);
#endif
    Options o;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--no-bench") o.bench = false;
        else if (a == "--sweep") o.sweep = true;
        else if (a == "--only" && i + 1 < argc) o.only = argv[++i];
        else if (a == "--model" && i + 1 < argc) o.model = argv[++i];
        else if (a == "--cell" && i + 1 < argc) o.cell = argv[++i];
        else if (a == "--rounds" && i + 1 < argc) o.rounds = std::clamp(std::atoi(argv[++i]), 1, 1000);
        else {
            std::fprintf(stderr, "unknown or invalid argument %s\n", a.c_str());
            return 2;
        }
    }
    try {
        device_tests(o);
        check(stages > 0, "at least one stage ran");
    } catch (const std::exception& e) {
        check(false, std::string("exception: ") + e.what());
    }
    std::printf("GPU_MUSE_2D%s %s checks=%d failures=%d\n", !o.only.empty() || !o.bench || !o.cell.empty() || Q8P_PART != 7 ? "_PARTIAL" : "", failures ? "FAIL" : "PASS", checks, failures);
    return failures ? 1 : 0;
}
#endif
