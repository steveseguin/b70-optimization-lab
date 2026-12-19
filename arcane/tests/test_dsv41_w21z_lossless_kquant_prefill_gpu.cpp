// Wave-21Z Track A. Single-launch 0-ULP K-quant (Q6_K, Q5_K) and Q8_0 wq_a prefill (M > 8), DeepSeek V4.1.
//
//   (host-only, -DB70_SHARED_HOST_ONLY)  validator / geometry / policy / plan checks
//   --gpu        independent M = 1 oracle (GemvMRKernel per-lane chains) == shipped M = 1 launchers (512 tokens),
//                then the slice wrappers (single launch) memcmp == 0 against it for M in PARITY_M, 4 data
//                patterns, 10 families; legacy slices and the direct launchers spot-checked; argument guards.
//   --gpu-abba   cold-DRAM (>= 256 MiB ring of distinct weights) A/B/B/A: A = M = 8 / 6 slices, B = single
//                launch, every cell output-compared; prints SPEEDUP and the policy table.
//
// Built with B70_DSV41_KQUANT_PF_STANDALONE: no xe2_gemv.hpp / xe2_dsv41_woa_strided.hpp.
#ifndef B70_DSV41_KQUANT_PF_STANDALONE
#define B70_DSV41_KQUANT_PF_STANDALONE 1
#endif
#include "deepseek41_lossless_prefill_slice.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70;
namespace q8 = b70::dsv41_lossless_q8_0;
namespace q8d = b70::dsv41_lossless_q8_0::detail;
namespace q6 = b70::dsv41_lossless_q6k;
namespace q6d = b70::dsv41_lossless_q6k::detail;
namespace q5 = b70::dsv41_lossless_q5k;
namespace q5d = b70::dsv41_lossless_q5k::detail;
namespace shx = b70::dsv41_lossless_shexp;
namespace pfs = b70::dsv41_lossless_pf_slice;
namespace q8pf = b70::dsv41_lossless_pf_slice::q8pf;
namespace kpf = b70::dsv41_lossless_pf_slice::kpf;

size_t checks = 0;
void require(bool ok, const char* what) {
    ++checks;
    if (!ok) throw std::runtime_error(what);
}
void* fake(uintptr_t p) { return reinterpret_cast<void*>(p); }

bool env_on(const char* name) {
    const char* s = std::getenv(name);
    return !(s && std::strcmp(s, "0") == 0);
}

void host_checks() {
    std::array<float, 1024 * 7> src{};
    std::array<float, 1024 * 11> dst{};
    std::array<float, 1024 * 3> aux{};
    for (int n = 1; n <= 1024; ++n) {
        pfs::SlicePlan plan{n, 8, src.data(), dst.data(), 7, 11, aux.data(), 3};
        int off = 0, calls = 0;
        require(plan.run_prefill([&](const float* x, float* y, float* kv, int m) {
            require(x == src.data() + off * 7 && y == dst.data() + off * 11 && kv == aux.data() + off * 3,
                    "tile pitches");
            require(m <= 512 && m >= (n > 512 ? 256 : 1), "tile size");
            ++calls;
            off += m;
            return true;
        }), "valid tiles");
        require(off == n && calls == 1 + (n > 512), "tile coverage");
    }
    pfs::SlicePlan plan{513, 8, src.data(), dst.data(), 7, 11};
    auto decline = [](const float*, float*, float*, int) { return false; };
    require(!plan.run_prefill(decline), "early decline");
    bool partial = false;
    try {
        plan.run_prefill([&](const float* x, float*, float* kv, int) { return !kv && x == src.data(); });
    } catch (const std::logic_error&) { partial = true; }
    require(partial, "partial dispatch cannot fall back");
    for (int n : {-1, 0, 1025}) {
        plan.total_rows = n;
        require(!plan.run_prefill([](const float*, float*, float*, int) { return true; }), "reject bad width");
    }
    constexpr uintptr_t T = uintptr_t(1) << 40;
    constexpr uintptr_t W = T, W2 = 2 * T, X = 3 * T, Y = 4 * T, Y2 = 5 * T;
    for (int M : {9, 16, 17, 255, 512}) {
        for (auto nk : {std::array{32768, 1280}, std::array{5120, 8192}, std::array{1280, 5120}})
            require(q6d::valid_pf_multi_io(true, fake(W), fake(X), fake(Y), M, nk[0], nk[1]), "q6 multi ok");
        require(q6d::valid_pf_dual_qkv_io(true, fake(W), fake(W2), fake(X), fake(Y), fake(Y2), M), "q6 qkv ok");
        require(q6d::valid_pf_woa_io(true, fake(W), fake(X), fake(Y), M), "q6 woa ok");
        for (auto nk : {std::array{5120, 2304}, std::array{5120, 8192}, std::array{32768, 1280}})
            require(q5d::valid_pf_multi_io(true, fake(W), fake(X), fake(Y), M, nk[0], nk[1]), "q5 multi ok");
        require(shx::detail::valid_pf_io(true, fake(W), fake(W2), fake(X), fake(Y), 10.0f, M, 2304, 5120), "shx ok");
        require(q8d::valid_pf_wq_a_io(true, fake(W), fake(X), fake(Y), M), "q8 wq_a ok");
    }
    for (int M : {-1, 0, 1, 8, 513, 1 << 16}) {
        require(!q6d::valid_pf_multi_io(true, fake(W), fake(X), fake(Y), M, 32768, 1280), "q6 M");
        require(!q6d::valid_pf_dual_qkv_io(true, fake(W), fake(W2), fake(X), fake(Y), fake(Y2), M), "q6 qkv M");
        require(!q6d::valid_pf_woa_io(true, fake(W), fake(X), fake(Y), M), "q6 woa M");
        require(!q5d::valid_pf_multi_io(true, fake(W), fake(X), fake(Y), M, 5120, 2304), "q5 M");
        require(!shx::detail::valid_pf_io(true, fake(W), fake(W2), fake(X), fake(Y), 10.0f, M, 2304, 5120), "shx M");
    }
    for (int M : {-1, 0, 1, 8}) require(!q8d::valid_pf_wq_a_io(true, fake(W), fake(X), fake(Y), M), "q8 wq_a M");
    // Shapes: wkv (512 x 5120), lm head and Q5_K wq_a stay off the prefill path; the Q8 multi contract is unchanged.
    for (auto nk : {std::array{512, 5120}, std::array{129280, 5120}, std::array{5120, 2304}, std::array{0, 1280}})
        require(!q6d::valid_pf_multi_io(true, fake(W), fake(X), fake(Y), 64, nk[0], nk[1]), "q6 shape");
    for (auto nk : {std::array{512, 5120}, std::array{1280, 5120}, std::array{5120, 4096}})
        require(!q5d::valid_pf_multi_io(true, fake(W), fake(X), fake(Y), 64, nk[0], nk[1]), "q5 shape");
    require(!q8d::valid_pf_multi_io(true, fake(W), fake(X), fake(Y), 64, 1280, 5120), "q8 multi keeps wq_a out");
    require(!q8d::supported_shape(1280, 5120) && q8d::q8_mr_cfg(1280, 5120, 1) == 0, "q8 decode unchanged");
    require(!q6d::supported_shape(1280, 5120) && q6d::q6k_mr_cfg(1280, 5120, 8) == 0, "q6 decode unchanged");
    // Alignment / overlap / ordering.
    require(!q6d::valid_pf_multi_io(false, fake(W), fake(X), fake(Y), 64, 32768, 1280), "q6 in order");
    require(!q6d::valid_pf_multi_io(true, fake(W + 8), fake(X), fake(Y), 64, 32768, 1280), "q6 w align");
    require(!q6d::valid_pf_multi_io(true, fake(W), fake(X + 16), fake(Y), 64, 32768, 1280), "q6 x align");
    require(!q6d::valid_pf_multi_io(true, fake(W), fake(X), fake(X + 64), 64, 32768, 1280), "q6 y in x");
    require(!q6d::valid_pf_dual_qkv_io(true, fake(W), fake(W), fake(X), fake(Y), fake(Y2), 64), "q6 wq == wkv");
    require(!q5d::valid_pf_multi_io(true, nullptr, fake(X), fake(Y), 64, 5120, 2304), "q5 null");
    require(!q5d::valid_pf_multi_io(true, fake(UINTPTR_MAX - 4095), fake(X), fake(Y), 64, 5120, 2304), "q5 ovf");
    require(!shx::detail::valid_pf_io(true, fake(W), fake(W), fake(X), fake(Y), 10.0f, 64, 2304, 5120), "g == u");
    for (float lim : {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()})
        require(!shx::detail::valid_pf_io(true, fake(W), fake(W2), fake(X), fake(Y), lim, 64, 2304, 5120), "lim");
    require(!shx::detail::valid_pf_io(true, fake(W), fake(W2), fake(X), fake(Y), 10.0f, 64, 2048, 5120), "FF");
    require(!q8d::valid_pf_wq_a_io(true, fake(W + 1), fake(X), fake(Y), 64), "q8 wq_a odd w");
    require(!q8d::valid_pf_wq_a_io(true, fake(W), fake(X), fake(X + 64), 64), "q8 wq_a y in x");
    // Geometry: 16 KiB double-buffered SLM, MT = 16.
    for (int f : {q6::pf::multi, q6::pf::dual_qkv, q6::pf::woa}) {
        const auto c = q6d::pf_cfg(f);
        require(2 * c.mt * q6::pf::kc * 4 <= 16384 && c.r >= 1 && c.r <= 4, "q6 cfg");
    }
    for (int f : {q5::pf::multi, q5::pf::shexp}) {
        const auto c = q5d::pf_cfg(f);
        require(2 * c.mt * q5::pf::kc * 4 <= 16384 && c.r >= 1 && c.r <= 4, "q5 cfg");
    }

    // Policy: never at M <= 8, never with B70_VERIFY_CHUNK < 8, overrides honored, env default on.
    const int width = verify_chunk_width();
    set_verify_chunk_width(kVerifyChunkMax);
    for (int i = 0; i < int(kpf::Family::none); ++i) {
        const auto f = kpf::Family(i);
        for (int M : {1, 8}) require(!kpf::selected(f, M), "kpf M <= 8");
        {
            kpf::ModeScope single(kpf::Mode::single);
            require(kpf::selected(f, 9) && kpf::selected(f, 512), "kpf single");
            {
                kpf::ModeScope legacy(kpf::Mode::legacy);
                require(!kpf::selected(f, 512), "kpf nested legacy");
            }
            require(kpf::selected(f, 512), "kpf restore");
            set_verify_chunk_width(4);
            require(!kpf::selected(f, 512), "kpf verify chunk");
            set_verify_chunk_width(kVerifyChunkMax);
        }
        const int m = kpf::min_m(f);
        require(m == 0 || m > 8, "kpf min_m");
        if (m > 8) require(kpf::selected(f, m) == env_on("B70_DSV41_LOSSLESS_KQUANT_PF"), "kpf auto at min_m");
        if (m > 9) require(!kpf::selected(f, m - 1), "kpf below min_m");
        if (m == 0) require(!kpf::selected(f, 512), "kpf disabled family");
    }
    require(!kpf::selected(kpf::Family::none, 512), "kpf none");
    require(kpf::multi_family(GGML_Q6_K, 32768, 1280) == kpf::Family::q6k_wq_b &&
            kpf::multi_family(GGML_Q6_K, 5120, 8192) == kpf::Family::q6k_wo_b &&
            kpf::multi_family(GGML_Q6_K, 1280, 5120) == kpf::Family::q6k_wq_a &&
            kpf::multi_family(GGML_Q5_K, 5120, 2304) == kpf::Family::q5k_sh_down &&
            kpf::multi_family(GGML_Q5_K, 5120, 8192) == kpf::Family::q5k_wo_b &&
            kpf::multi_family(GGML_Q5_K, 32768, 1280) == kpf::Family::q5k_wq_b &&
            kpf::multi_family(GGML_Q5_K, 1280, 5120) == kpf::Family::none &&
            kpf::multi_family(GGML_Q8_0, 32768, 1280) == kpf::Family::none &&
            kpf::multi_family(GGML_Q6_K, 512, 5120) == kpf::Family::none, "kpf family");
    require(q8pf::pf_family(1280, 5120) == q8pf::Family::wq_a && q8pf::multi_family(1280, 5120) == q8pf::Family::none &&
            q8pf::pf_family(32768, 1280) == q8pf::Family::wq_b, "q8pf wq_a family");
    for (int M : {1, 8}) require(!q8pf::selected(q8pf::Family::wq_a, M), "q8 wq_a M <= 8");
    {
        q8pf::ModeScope single(q8pf::Mode::single);
        require(q8pf::selected(q8pf::Family::wq_a, 9), "q8 wq_a single");
    }
    if (q8pf::min_m(q8pf::Family::wq_a) == 0) require(!q8pf::selected(q8pf::Family::wq_a, 512), "q8 wq_a off");
    set_verify_chunk_width(width);

    // wq_a plan: VerifyScope, M > 8, types, row bytes.
    {
        VerifyScope vs;
        auto* x = static_cast<const float*>(fake(X));
        auto* y = static_cast<float*>(fake(Y));
        require(pfs::plan_wq_a(true, GGML_Q8_0, fake(W), ggml_row_bytes(GGML_Q8_0, 5120), x, y, 64, true), "pq8");
        require(!pfs::plan_wq_a(true, GGML_Q8_0, fake(W), ggml_row_bytes(GGML_Q8_0, 5120), x, y, 64, false), "q8 off");
#ifndef B70_XE_LPG
        require(pfs::plan_wq_a(true, GGML_Q6_K, fake(W), ggml_row_bytes(GGML_Q6_K, 5120), x, y, 64, false), "pq6");
#endif
        require(!pfs::plan_wq_a(true, GGML_Q5_K, fake(W), ggml_row_bytes(GGML_Q5_K, 5120), x, y, 64, true), "pq5");
        require(!pfs::plan_wq_a(true, GGML_Q6_K, fake(W), ggml_row_bytes(GGML_Q6_K, 5120) + 2, x, y, 64, true), "rb");
        require(!pfs::plan_wq_a(true, GGML_Q6_K, fake(W), ggml_row_bytes(GGML_Q6_K, 5120), x, y, 8, true), "M8");
        require(!pfs::plan_wq_a(true, GGML_Q6_K, fake(W), ggml_row_bytes(GGML_Q6_K, 5120), x,
                                static_cast<float*>(fake(X + 64)), 64, true), "alias");
        // Standalone builds reject Q5_K wo_a (its slice launcher header is dropped).
        require(!pfs::plan_strided_woa(true, GGML_Q5_K, fake(W), ggml_row_bytes(GGML_Q5_K, 4096), 4096, 8192, x, y,
                                       64, true).total_rows, "q5 woa standalone");
    }
    require(!pfs::plan_wq_a(true, GGML_Q6_K, fake(W), ggml_row_bytes(GGML_Q6_K, 5120),
                            static_cast<const float*>(fake(X)), static_cast<float*>(fake(Y)), 64, true),
            "wq_a plan needs VerifyScope");
}
} // namespace

#ifdef B70_SHARED_HOST_ONLY
int main() {
    try {
        host_checks();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("CPU W21Z host checks=%zu failures=0\n", checks);
    return 0;
}
#elif defined(B70_XE_LPG)
int main() {
    host_checks();
    sycl::queue q{sycl::property::queue::in_order()};
    require(!q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, nullptr, nullptr, nullptr, 16, 32768, 1280), "l6");
    require(!q5::try_launch_dsv41_lossless_prefill_multirow_q5k(q, nullptr, nullptr, nullptr, 16, 5120, 2304), "l5");
    require(!q8::try_launch_dsv41_lossless_prefill_wq_a_q8_0(q, nullptr, nullptr, nullptr, 16), "l8");
    std::printf("XE_LPG W21Z prefill disabled checks=%zu\n", checks);
    return 0;
}
#else
namespace {
enum Fam { Q8_WQA, Q6_WQB, Q6_WOB, Q6_WQA, Q6_WOA, Q6_QKV, Q5_SHD, Q5_WOB, Q5_WQB, Q5_SHX, NFAM };
struct FamInfo {
    const char* name;
    uint32_t type;
    int rows0, rows1;  // weight rows of w0 / w1 (w1 = 0: none)
    int K, x_pitch;
    int y0, y1;        // output pitch of out0 / out1 (y1 = 0: none)
    int kind;          // 0 multi, 1 woa, 2 dual_qkv, 3 shexp
};
constexpr FamInfo kFam[NFAM] = {
    {"q8_wq_a", GGML_Q8_0, 1280, 0, 5120, 5120, 1280, 0, 0},
    {"q6k_wq_b", GGML_Q6_K, 32768, 0, 1280, 1280, 32768, 0, 0},
    {"q6k_wo_b", GGML_Q6_K, 5120, 0, 8192, 8192, 5120, 0, 0},
    {"q6k_wq_a", GGML_Q6_K, 1280, 0, 5120, 5120, 1280, 0, 0},
    {"q6k_wo_a", GGML_Q6_K, 8192, 0, 4096, 32768, 8192, 0, 1},
    {"q6k_dual_qkv", GGML_Q6_K, 1280, 512, 5120, 5120, 1280, 512, 2},
    {"q5k_sh_down", GGML_Q5_K, 5120, 0, 2304, 2304, 5120, 0, 0},
    {"q5k_wo_b", GGML_Q5_K, 5120, 0, 8192, 8192, 5120, 0, 0},
    {"q5k_wq_b", GGML_Q5_K, 32768, 0, 1280, 1280, 32768, 0, 0},
    {"q5k_shexp", GGML_Q5_K, 2304, 2304, 5120, 5120, 2304, 0, 3},
};
constexpr float LIMIT = 10.0f;
#ifdef B70_DSV41_WIDE_TEST
constexpr int MAXM = 1024;
constexpr std::array PARITY_M{513, 641, 1023, 1024};
#else
constexpr int MAXM = 512;
constexpr std::array PARITY_M{9, 16, 17, 32, 37, 64, 255, 256, 511, 512};
#endif
constexpr std::array ABBA_M{9, 16, 32, 64, 128, 256, 512};
constexpr size_t RING_BYTES = size_t(256) << 20;

bool selected(int fam, int M) {
    switch (fam) {
        case Q8_WQA: return q8pf::selected(q8pf::Family::wq_a, M);
        case Q6_WQB: return kpf::selected(kpf::Family::q6k_wq_b, M);
        case Q6_WOB: return kpf::selected(kpf::Family::q6k_wo_b, M);
        case Q6_WQA: return kpf::selected(kpf::Family::q6k_wq_a, M);
        case Q6_WOA: return kpf::selected(kpf::Family::q6k_wo_a, M);
        case Q6_QKV: return kpf::selected(kpf::Family::q6k_dual_qkv, M);
        case Q5_SHD: return kpf::selected(kpf::Family::q5k_sh_down, M);
        case Q5_WOB: return kpf::selected(kpf::Family::q5k_wo_b, M);
        case Q5_WQB: return kpf::selected(kpf::Family::q5k_wq_b, M);
        default: return kpf::selected(kpf::Family::q5k_shexp, M);
    }
}
int min_m(int fam) {
    if (fam == Q8_WQA) return q8pf::min_m(q8pf::Family::wq_a);
    static constexpr kpf::Family map[NFAM] = {kpf::Family::none, kpf::Family::q6k_wq_b, kpf::Family::q6k_wo_b,
        kpf::Family::q6k_wq_a, kpf::Family::q6k_wo_a, kpf::Family::q6k_dual_qkv, kpf::Family::q5k_sh_down,
        kpf::Family::q5k_wo_b, kpf::Family::q5k_wq_b, kpf::Family::q5k_shexp};
    return kpf::min_m(map[fam]);
}

inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
inline uint32_t hash3(uint32_t seed, uint32_t a, uint32_t b) { return mix32(seed ^ mix32(a ^ mix32(b + 0x9e3779b9u))); }

auto props() {
    namespace oneapi = sycl::ext::oneapi::experimental;
    return oneapi::properties{sycl::ext::intel::experimental::grf_size<128>, oneapi::sub_group_size<16>};
}

size_t block_bytes(uint32_t t) { return t == GGML_Q8_0 ? 34 : t == GGML_Q6_K ? 210 : 176; }
int block_elems(uint32_t t) { return t == GGML_Q8_0 ? 32 : 256; }
size_t wbytes(const FamInfo& f, int rows) { return rows ? size_t(rows) * (f.K / block_elems(f.type)) * block_bytes(f.type) : 0; }

// One work-item per block: random quant bytes, then FP16 scales by mode (0 normal; 1 mixed subnormal / 0 / large).
struct GenWeights {
    uint8_t* w;
    uint32_t seed, type;
    int mode;
    uint16_t scale(uint32_t h) const {
        uint16_t d = uint16_t(0x1800u + (h & 0x7ffu));
        if (mode == 1) {
            switch ((h >> 12) & 7u) {
                case 0: case 1: d = uint16_t(1u + (h & 0x3feu)); break;
                case 2: d = 0; break;
                case 5: case 6: d = uint16_t(0x5000u + (h & 0x3ffu)); break;
                case 7: d = 0x6bffu; break;
                default: break;
            }
        }
        return uint16_t(d | ((h >> 31) << 15));
    }
    void operator()(sycl::id<1> id) const {
        const uint32_t i = uint32_t(id[0]);
        const size_t bb = type == GGML_Q8_0 ? 34 : type == GGML_Q6_K ? 210 : 176;
        uint8_t* blk = w + size_t(i) * bb;
        for (size_t j = 0; j < bb; j += 4) {
            const uint32_t r = hash3(seed, i, uint32_t(j + 1));
            for (size_t k = 0; k < 4 && j + k < bb; ++k) blk[j + k] = uint8_t(r >> (8 * k));
        }
        const uint32_t h = hash3(seed, i, 0);
        auto put = [&](size_t off, uint16_t v) { blk[off] = uint8_t(v & 0xffu); blk[off + 1] = uint8_t(v >> 8); };
        if (type == GGML_Q8_0) put(0, scale(h));
        else if (type == GGML_Q6_K) put(208, scale(h));
        else { put(0, scale(h)); put(2, scale(mix32(h ^ 0x5bd1e995u))); }
    }
};

// X modes: 0 uniform [-2, 2); 1 subnormal / tiny / +-0; 2 large +-2^10..2^17; 3 specials + negatives.
struct GenX {
    float* x;
    uint32_t seed;
    int mode;
    void operator()(sycl::id<1> id) const {
        const uint32_t i = uint32_t(id[0]);
        const uint32_t h = hash3(seed, i, 0x51u);
        const uint32_t sign = h & 0x80000000u;
        float v;
        if (mode == 0) {
            v = float(h >> 8) * 0x1p-22f - 2.0f;
        } else if (mode == 1) {
            const uint32_t sel = (h >> 24) & 3u;
            v = sel == 0 ? sycl::bit_cast<float>(sign | (h & 0x007fffffu))
              : sel == 1 ? sycl::bit_cast<float>(sign | ((1u + (h & 15u)) << 23) | (h & 0x7fffffu))
              : sel == 2 ? sycl::bit_cast<float>(sign)
                         : float(int32_t(h & 0xffffu) - 32768) * 0x1p-15f;
        } else if (mode == 2) {
            v = sycl::bit_cast<float>(sign | ((127u + 10u + (h & 7u)) << 23) | ((h >> 3) & 0x7fffffu));
        } else {
            const uint32_t sel = (h >> 28) & 7u;
            v = sel == 0 ? 0x1p17f : sel == 1 ? -0x1p17f : sel == 2 ? 1.0f : sel == 3 ? -1.0f
              : sel == 4 ? -0.0f : -float(h & 0xffffu) * 0x1p-12f;
        }
        x[i] = v;
    }
};

inline uint16_t u16(const uint8_t* p) { return uint16_t(p[0] | (uint16_t(p[1]) << 8)); }
inline uint32_t u32(const uint8_t* p) {
    return uint32_t(p[0]) | (uint32_t(p[1]) << 8) | (uint32_t(p[2]) << 16) | (uint32_t(p[3]) << 24);
}

// Independent transcriptions of GemvMRKernel's per-lane M = 1 chains (xe2_gemv.hpp), byte-wise loads.
struct Oracle {
    int fam;
    uint32_t type;
    const uint8_t *w0, *w1;
    const float* x;
    float *y0, *y1;
    int rows, K, x_pitch, y0p, y1p, M;
    float limit;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return props(); }
    static float dot_q8(const uint8_t* w, const float* x, int K, int lane) {
        float acc = 0.0f;
        for (int b = 0; b < K / 32; ++b) {
            const uint8_t* blk = w + size_t(b) * 34;
            const float d = f16_bits_to_f32(u16(blk));
            const float q0 = float(int8_t(blk[2 + lane * 2])), q1 = float(int8_t(blk[3 + lane * 2]));
            acc = mac(acc, d, q0 * x[b * 32 + lane * 2] + q1 * x[b * 32 + lane * 2 + 1]);
        }
        return acc;
    }
    static float dot_q6(const uint8_t* w, const float* x, int K, int lane) {
        const int q_sel = lane >> 3, l4 = (lane & 7) * 4, is = (lane >> 2) & 1;
        float acc = 0.0f;
        for (int b = 0; b < K / 256; ++b) {
            const uint8_t* blk = w + size_t(b) * 210;
            const float d = f16_bits_to_f32(u16(blk + 208));
            for (int h = 0; h < 2; ++h) {
                const float sc_lo = d * float(int8_t(blk[192 + h * 8 + q_sel * 2 + is]));
                const float sc_hi = d * float(int8_t(blk[192 + h * 8 + 4 + q_sel * 2 + is]));
                const float* xl = x + b * 256 + h * 128 + q_sel * 32 + l4;
                const float* xh = xl + 64;
                float wl[4], wh[4];
                for (int j = 0; j < 4; ++j) {
                    const uint32_t ql = blk[h * 64 + lane * 4 + j], qh = blk[128 + h * 32 + l4 + j];
                    wl[j] = float(int((ql & 15u) | (((qh >> (q_sel * 2)) & 3u) << 4)) - 32);
                    wh[j] = float(int((ql >> 4) | (((qh >> (4 + q_sel * 2)) & 3u) << 4)) - 32);
                }
                const float dl = mac(mac(mac(wl[0] * xl[0], wl[1], xl[1]), wl[2], xl[2]), wl[3], xl[3]);
                const float dh = mac(mac(mac(wh[0] * xh[0], wh[1], xh[1]), wh[2], xh[2]), wh[3], xh[3]);
                acc = mac(mac(acc, sc_lo, dl), sc_hi, dh);
            }
        }
        return acc;
    }
    // GemvMRKernel<GGML_Q5_K, 1, R> M_BATCH == 1 branch.
    static float dot_q5(const uint8_t* w, const float* x, int K, int lane) {
        const int grp2 = lane >> 3, l4 = (lane & 7) * 4, sh = grp2 * 16;
        float acc = 0.0f;
        for (int b = 0; b < K / 256; ++b) {
            const uint8_t* blk = w + size_t(b) * 176;
            const uint32_t h0 = u32(blk), s0 = u32(blk + 4), s1 = u32(blk + 8), s2 = u32(blk + 12);
            const float d = f16_bits_to_f32(uint16_t(h0 & 0xffffu)), dmin = f16_bits_to_f32(uint16_t(h0 >> 16));
            const uint32_t hv = u32(blk + 16 + 4 * (lane & 7));
            for (int g = 0; g < 2; ++g) {
                float d1, dm1, d2, dm2;
                if (g == 0) {
                    d1 = d * float((s0 >> sh) & 63u);
                    dm1 = dmin * float((s1 >> sh) & 63u);
                    d2 = d * float((s0 >> (sh + 8)) & 63u);
                    dm2 = dmin * float((s1 >> (sh + 8)) & 63u);
                } else {
                    const uint32_t b0 = (s2 >> sh) & 0xffu, b1 = (s2 >> (sh + 8)) & 0xffu;
                    d1 = d * float((b0 & 15u) | (((s0 >> sh) & 0xc0u) >> 2));
                    dm1 = dmin * float((b0 >> 4) | (((s1 >> sh) & 0xc0u) >> 2));
                    d2 = d * float((b1 & 15u) | (((s0 >> (sh + 8)) & 0xc0u) >> 2));
                    dm2 = dmin * float((b1 >> 4) | (((s1 >> (sh + 8)) & 0xc0u) >> 2));
                }
                const uint32_t qv = u32(blk + 48 + 4 * (g * 16 + lane));
                const uint32_t u1 = 1u << ((2 * g + grp2) * 2), u2 = 2u << ((2 * g + grp2) * 2);
                const float* xl = x + b * 256 + (2 * g + grp2) * 64 + l4;
                const float* xh = xl + 32;
                float ql[4], qh[4];
                for (int i = 0; i < 4; ++i) {
                    ql[i] = float(((qv >> (i * 8)) & 15u) + (((hv >> (i * 8)) & u1) ? 16u : 0u));
                    qh[i] = float(((qv >> (i * 8 + 4)) & 15u) + (((hv >> (i * 8)) & u2) ? 16u : 0u));
                }
                const float sl = mac(mac(mac(ql[0] * xl[0], ql[1], xl[1]), ql[2], xl[2]), ql[3], xl[3]);
                const float xl_s = xl[0] + xl[1] + xl[2] + xl[3];
                const float sha = mac(mac(mac(qh[0] * xh[0], qh[1], xh[1]), qh[2], xh[2]), qh[3], xh[3]);
                const float xh_s = xh[0] + xh[1] + xh[2] + xh[3];
                acc = mac(mac(mac(mac(acc, d1, sl), -dm1, xl_s), d2, sha), -dm2, xh_s);
            }
        }
        return acc;
    }
    float dot(const uint8_t* w, const float* xr, int lane) const {
        return type == GGML_Q8_0 ? dot_q8(w, xr, K, lane) : type == GGML_Q6_K ? dot_q6(w, xr, K, lane)
                                                                               : dot_q5(w, xr, K, lane);
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const size_t id = it.get_global_linear_id() / 16;
        const int row = int(id % size_t(rows)), tok = int(id / size_t(rows));
        if (tok >= M) return;
        const size_t rb = size_t(K / (type == GGML_Q8_0 ? 32 : 256)) * (type == GGML_Q8_0 ? 34 : type == GGML_Q6_K ? 210 : 176);
        const float* xr = x + size_t(tok) * x_pitch + (fam == Q6_WOA ? size_t(row / 1024) * 4096 : 0);
        const uint8_t* wr = fam == Q6_QKV && row >= 1280 ? w1 + size_t(row - 1280) * rb : w0 + size_t(row) * rb;
        float v = sycl::reduce_over_group(sg, dot(wr, xr, lane), sycl::plus<float>()) + 0.0f;
        if (fam == Q5_SHX) {
            const float u = sycl::reduce_over_group(sg, dot(w1 + size_t(row) * rb, xr, lane), sycl::plus<float>()) + 0.0f;
            const float gg = sycl::fmin(v, limit);
            const float uu = sycl::fmax(-limit, sycl::fmin(u, limit));
            v = (gg / (1.0f + sycl::exp(-gg))) * uu;
        }
        if (lane != 0) return;
        if (fam == Q6_QKV && row >= 1280) y1[size_t(tok) * y1p + (row - 1280)] = v;
        else y0[size_t(tok) * y0p + row] = v;
    }
};

struct Mismatch {
    const uint32_t *a, *b;
    uint32_t* count;
    void operator()(sycl::id<1> i) const {
        if (a[i] != b[i]) sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(*count)++;
    }
};

template<class T>
T* dalloc(sycl::queue& q, size_t count) {
    auto* p = static_cast<T*>(sycl::aligned_alloc_device(64, std::max<size_t>(count, 1) * sizeof(T), q));
    require(p != nullptr, "device allocation");
    return p;
}

struct Slot {
    uint8_t *w0 = nullptr, *w1 = nullptr;
    float *x = nullptr, *a0 = nullptr, *a1 = nullptr, *b0 = nullptr, *b1 = nullptr;
};

void gen_slot(sycl::queue& q, const FamInfo& f, const Slot& s, uint32_t seed, int pattern) {
    const int smode = pattern == 1 || pattern == 2 ? 1 : 0;
    const size_t nb = size_t(f.K / block_elems(f.type));
    q.parallel_for(sycl::range<1>(size_t(f.rows0) * nb), GenWeights{s.w0, seed * 2 + 1, f.type, smode});
    if (f.rows1) q.parallel_for(sycl::range<1>(size_t(f.rows1) * nb), GenWeights{s.w1, seed * 2 + 2, f.type, smode});
    q.parallel_for(sycl::range<1>(size_t(MAXM) * f.x_pitch), GenX{s.x, seed * 7 + 3, pattern});
}

Slot alloc_slot(sycl::queue& q, const FamInfo& f, bool ab) {
    Slot s;
    s.w0 = dalloc<uint8_t>(q, wbytes(f, f.rows0));
    s.w1 = dalloc<uint8_t>(q, f.rows1 ? wbytes(f, f.rows1) : 4096);  // scratch wkv for the wq_a M = 1 check
    s.x = dalloc<float>(q, size_t(MAXM) * f.x_pitch);
    s.a0 = dalloc<float>(q, size_t(MAXM) * f.y0 + 64);
    s.a1 = dalloc<float>(q, size_t(MAXM) * std::max(f.y1, 512) + 64);
    if (ab) {
        s.b0 = dalloc<float>(q, size_t(MAXM) * f.y0 + 64);
        s.b1 = dalloc<float>(q, size_t(MAXM) * std::max(f.y1, 512) + 64);
    }
    return s;
}

void free_slot(sycl::queue& q, Slot& s) {
    for (void* p : {static_cast<void*>(s.w0), static_cast<void*>(s.w1), static_cast<void*>(s.x),
                    static_cast<void*>(s.a0), static_cast<void*>(s.a1), static_cast<void*>(s.b0),
                    static_cast<void*>(s.b1)})
        if (p) sycl::free(p, q);
    s = {};
}

void oracle(sycl::queue& q, int fam, const Slot& s, float* y0, float* y1, int M) {
    const FamInfo& f = kFam[fam];
    const int rows = f.rows0 + (fam == Q6_QKV ? f.rows1 : 0);
    q.parallel_for(sycl::nd_range<1>(size_t(rows) * M * 16, 128),
                   Oracle{fam, f.type, s.w0, s.w1, s.x, y0, y1, rows, f.K, f.x_pitch, f.y0, f.y1, M, LIMIT});
}

// Shipped M = 1 launchers, one token per launch. wq_a has no standalone lossless launcher: its M = 1 rows run
// through the shipped dual-QKV launcher (same per-row chain) with a scratch wkv.
void shipped_m1(sycl::queue& q, int fam, const Slot& s, float* y0, float* y1, int M) {
    const FamInfo& f = kFam[fam];
    float* kv_scratch = y1;  // a1 / b1 hold >= MAXM * 512 floats
    for (int m = 0; m < M; ++m) {
        const float* x = s.x + size_t(m) * f.x_pitch;
        float* o0 = y0 + size_t(m) * f.y0;
        bool ok = false;
        switch (fam) {
            case Q8_WQA: ok = q8::try_launch_dsv41_lossless_dual_qkv_q8_0(q, s.w0, s.w1, x, o0, kv_scratch, 1); break;
            case Q6_WQA: ok = q6::try_launch_dsv41_lossless_dual_qkv_q6k(q, s.w0, s.w1, x, o0, kv_scratch, 1); break;
            case Q6_WQB: ok = q6::try_launch_dsv41_lossless_multirow_q6k(q, s.w0, x, o0, 1, f.rows0, f.K, 2); break;
            case Q6_WOB: ok = q6::try_launch_dsv41_lossless_multirow_q6k(q, s.w0, x, o0, 1, f.rows0, f.K); break;
            case Q6_WOA: ok = q6::launch_dsv41_lossless_strided_woa_1launch_q6k(q, s.w0, x, o0, 1); break;
            case Q6_QKV:
                ok = q6::try_launch_dsv41_lossless_dual_qkv_q6k(q, s.w0, s.w1, x, o0, y1 + size_t(m) * f.y1, 1);
                break;
            case Q5_SHX:
                ok = shx::try_launch_dsv41_lossless_dual_shexp(q, s.w0, s.w1, x, o0, LIMIT, 1, 2304, 5120);
                break;
            default: ok = q5::try_launch_dsv41_lossless_q5k_multi_row(q, s.w0, x, o0, 1, f.rows0, f.K); break;
        }
        require(ok, "shipped M=1 launcher declined");
    }
}

// The graph's call for this family (under the caller's VerifyScope / ModeScopes).
bool wrapper(sycl::queue& q, int fam, const uint8_t* w0, const uint8_t* w1, const float* x, float* y0, float* y1,
             int M) {
    const FamInfo& f = kFam[fam];
    const size_t rb = ggml_row_bytes(f.type, f.K);
    switch (f.kind) {
        case 1: return pfs::try_launch_sliced_strided_woa_lossless(q, f.type, w0, rb, f.K, f.y0, x, y0, M, true);
        case 2:
            return pfs::try_launch_sliced_dual_qkv_lossless(q, f.type, f.type, w0, w1, rb, rb, x, y0, y1, M, 1280, 512,
                                                            5120, true);
        case 3:
            return pfs::try_launch_sliced_dual_shexp_lossless(q, f.type, f.type, w0, w1, rb, rb, x, y0, LIMIT, M, 2304,
                                                              5120, true);
        default: return pfs::try_launch_sliced_multirow_lossless(q, f.type, w0, rb, x, y0, M, f.rows0, f.K, true);
    }
}

bool direct(sycl::queue& q, int fam, const Slot& s, float* y0, float* y1, int M) {
    const FamInfo& f = kFam[fam];
    switch (fam) {
        case Q8_WQA: return q8::try_launch_dsv41_lossless_prefill_wq_a_q8_0(q, s.w0, s.x, y0, M);
        case Q6_WOA: return q6::try_launch_dsv41_lossless_prefill_strided_woa_q6k(q, s.w0, s.x, y0, M);
        case Q6_QKV: return q6::try_launch_dsv41_lossless_prefill_dual_qkv_q6k(q, s.w0, s.w1, s.x, y0, y1, M);
        case Q5_SHX:
            return shx::try_launch_dsv41_lossless_prefill_dual_shexp_q5k(q, s.w0, s.w1, s.x, y0, LIMIT, M, 2304, 5120);
        case Q6_WQB: case Q6_WOB: case Q6_WQA:
            return q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, s.w0, s.x, y0, M, f.rows0, f.K);
        default: return q5::try_launch_dsv41_lossless_prefill_multirow_q5k(q, s.w0, s.x, y0, M, f.rows0, f.K);
    }
}

// A for wq_a (no slice launcher in the graph's slice header): M = 8 slices on the same per-row chain the graph's
// project_rows runs (GemvMRKernel<., 8, 1> for N = 1280). Q8_0: the R = 1 lossless kernel; Q6_K: R = 2 (no R = 1).
void wq_a_slices(sycl::queue& q, int fam, const uint8_t* w, const float* x, float* y, int M) {
    for (int off = 0; off < M; off += 8) {
        const int s = std::min(8, M - off);
        const float* xs = x + size_t(off) * 5120;
        float* ys = y + size_t(off) * 1280;
        q8d::with_rows(s, [&](auto rows) {
            constexpr int m = decltype(rows)::value;
            if (fam == Q8_WQA)
                q.parallel_for(sycl::nd_range<1>(size_t(1280) * 16, 128), q8d::Dsv41LosslessQ8MultiRowKernel<m, 1>{w, xs, ys, 1280, 5120});
            else
                q.parallel_for(sycl::nd_range<1>(size_t(1280 / 2) * 16, 128), q6d::Dsv41LosslessQ6kMultiRowKernel<m, 2>{w, xs, ys, 1280, 5120});
        });
    }
}

struct Host {
    sycl::queue& q;
    float* p;
    Host(sycl::queue& queue, size_t count) : q(queue), p(sycl::malloc_host<float>(count, queue)) {
        require(p != nullptr, "host allocation");
    }
    ~Host() { sycl::free(p, q); }
    void get(const float* d, size_t count) { q.memcpy(p, d, count * sizeof(float)).wait_and_throw(); }
};

size_t parity_cases = 0, parity_floats = 0, guards = 0;

void compare_prefix(const char* fam, const char* what, int M, int pattern, const float* ref, const float* got,
                    size_t pitch, size_t total) {
    const size_t n = size_t(M) * pitch;
    if (std::memcmp(ref, got, n * sizeof(float)) != 0) {
        for (size_t i = 0; i < n; ++i) {
            uint32_t a, b;
            std::memcpy(&a, ref + i, 4);
            std::memcpy(&b, got + i, 4);
            if (a != b) {
                std::fprintf(stderr, "%s %s M=%d pattern=%d first mismatch i=%zu (tok=%zu col=%zu) ref=%08x got=%08x\n",
                             fam, what, M, pattern, i, i / pitch, i % pitch, a, b);
                break;
            }
        }
        throw std::runtime_error("0-ULP parity failed");
    }
    for (size_t i = n; i < total; ++i) {
        uint32_t b;
        std::memcpy(&b, got + i, 4);
        if (b != UINT32_MAX) {
            std::fprintf(stderr, "%s %s M=%d pattern=%d write past M rows at %zu\n", fam, what, M, pattern, i);
            throw std::runtime_error("canary overwritten");
        }
    }
    parity_floats += n;
}

void parity(sycl::queue& q) {
    for (int fam = 0; fam < NFAM; ++fam) {
        const FamInfo& f = kFam[fam];
        Slot s = alloc_slot(q, f, true);
        const size_t n0 = size_t(MAXM) * f.y0 + 64, n1 = f.y1 ? size_t(MAXM) * f.y1 + 64 : 0;
        Host r0(q, n0), r1(q, std::max<size_t>(n1, 1)), g0(q, n0), g1(q, std::max<size_t>(n1, 1));
        const bool wqa = fam == Q8_WQA || fam == Q6_WQA;
        for (int pattern = 0; pattern < 4; ++pattern) {
            gen_slot(q, f, s, uint32_t(0x21b0 + fam * 16 + pattern), pattern);
            oracle(q, fam, s, s.a0, s.a1, MAXM);
            shipped_m1(q, fam, s, s.b0, s.b1, MAXM);
            r0.get(s.a0, size_t(MAXM) * f.y0);
            g0.get(s.b0, size_t(MAXM) * f.y0);
            require(std::memcmp(r0.p, g0.p, size_t(MAXM) * f.y0 * sizeof(float)) == 0, "oracle != shipped M=1");
            if (f.y1) {
                r1.get(s.a1, size_t(MAXM) * f.y1);
                g1.get(s.b1, size_t(MAXM) * f.y1);
                require(std::memcmp(r1.p, g1.p, size_t(MAXM) * f.y1 * sizeof(float)) == 0, "oracle != shipped kv");
            }
            std::printf("ORACLE family=%s pattern=%d tokens=%d shipped_m1_memcmp=0\n", f.name, pattern, MAXM);
            auto run = [&](const char* what, int M, auto&& launch) {
                q.memset(s.b0, 0xff, n0 * sizeof(float));
                if (f.y1) q.memset(s.b1, 0xff, n1 * sizeof(float));
                require(launch(M), "launch declined");
                g0.get(s.b0, n0);
                compare_prefix(f.name, what, M, pattern, r0.p, g0.p, size_t(f.y0), n0);
                if (f.y1) {
                    g1.get(s.b1, n1);
                    compare_prefix(f.name, what, M, pattern, r1.p, g1.p, size_t(f.y1), n1);
                }
                ++parity_cases;
                std::printf("PARITY family=%s path=%s M=%d pattern=%d memcmp=0 max_ulp_diff=0\n", f.name, what, M,
                            pattern);
            };
            VerifyScope vs;
            {
                q8pf::ModeScope m8(q8pf::Mode::single);
                kpf::ModeScope mk(kpf::Mode::single);
                for (int M : PARITY_M)
                    run("single", M, [&](int m) { return wrapper(q, fam, s.w0, s.w1, s.x, s.b0, s.b1, m); });
            }
            {
                q8pf::ModeScope m8(q8pf::Mode::legacy);
                kpf::ModeScope mk(kpf::Mode::legacy);
                if (wqa) {
                    require(!wrapper(q, fam, s.w0, s.w1, s.x, s.b0, s.b1, 37), "wq_a legacy must decline");
                    run("legacy", 37, [&](int m) { wq_a_slices(q, fam, s.w0, s.x, s.b0, m); return true; });
                } else {
                    run("legacy", 37, [&](int m) { return wrapper(q, fam, s.w0, s.w1, s.x, s.b0, s.b1, m); });
                }
            }
            run("direct", 255, [&](int m) { return direct(q, fam, s, s.b0, s.b1, m); });
        }
        free_slot(q, s);
    }
    std::printf("GPU 0-ULP parity_cases=%zu floats=%zu failures=0\n", parity_cases, parity_floats);
}

void guard_checks(sycl::queue& q) {
    const FamInfo& f = kFam[Q6_WQB];
    Slot s = alloc_slot(q, f, false);
    const size_t on = size_t(MAXM) * 32768 + 64;
    float* out = dalloc<float>(q, on);
    q.memset(out, 0xff, on * sizeof(float)).wait_and_throw();
    sycl::queue ooo(q.get_context(), q.get_device());
    auto* w = s.w0;
    auto* x = s.x;
    auto expect = [&](bool launched, const char* what) {
        if (launched) {
            std::fprintf(stderr, "guard accepted: %s\n", what);
            throw std::runtime_error("guard failed");
        }
        ++guards;
    };
    expect(q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, w, x, out, 8, 32768, 1280), "M=8");
    expect(q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, w, x, out, 0, 32768, 1280), "M=0");
    expect(q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, w, x, out, 513, 32768, 1280), "M=513");
    expect(q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, w, x, out, 64, 512, 5120), "wkv shape");
    expect(q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, w, x, out, 64, 129280, 5120), "head shape");
    expect(q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, nullptr, x, out, 64, 32768, 1280), "null w");
    expect(q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, w, nullptr, out, 64, 32768, 1280), "null x");
    expect(q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, w, x, nullptr, 64, 32768, 1280), "null out");
    expect(q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, w + 2, x, out, 64, 32768, 1280), "w align");
    expect(q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, w, x + 4, out, 64, 32768, 1280), "x align");
    expect(q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, w, x, out + 4, 64, 32768, 1280), "out align");
    expect(q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, w, x, x + 1280 * 16, 64, 32768, 1280), "out in x");
    expect(q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, w, x, reinterpret_cast<float*>(w + 64), 64, 32768,
                                                              1280), "out in w");
    expect(q6::try_launch_dsv41_lossless_prefill_multirow_q6k(ooo, w, x, out, 64, 32768, 1280), "out of order");
    expect(q6::try_launch_dsv41_lossless_prefill_strided_woa_q6k(q, w, x, out, 8), "woa M=8");
    expect(q6::try_launch_dsv41_lossless_prefill_strided_woa_q6k(q, w, x, x + 64, 9), "woa out in x");
    expect(q6::try_launch_dsv41_lossless_prefill_dual_qkv_q6k(q, w, w, x, out, out + 1280 * 64, 64), "wq == wkv");
    expect(q6::try_launch_dsv41_lossless_prefill_dual_qkv_q6k(q, w, w + 1280 * 4200, x, out, out + 64, 64), "qa/kv");
    expect(q6::try_launch_dsv41_lossless_prefill_dual_qkv_q6k(q, w, w + 1280 * 4200, x, out, nullptr, 64), "null kv");
    expect(q5::try_launch_dsv41_lossless_prefill_multirow_q5k(q, w, x, out, 8, 5120, 2304), "q5 M=8");
    expect(q5::try_launch_dsv41_lossless_prefill_multirow_q5k(q, w, x, out, 64, 1280, 5120), "q5 wq_a");
    expect(q5::try_launch_dsv41_lossless_prefill_multirow_q5k(q, w + 8, x, out, 64, 5120, 2304), "q5 w align");
    expect(q5::try_launch_dsv41_lossless_prefill_multirow_q5k(ooo, w, x, out, 64, 5120, 2304), "q5 ooo");
    for (float lim : {0.0f, -2.0f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()})
        expect(shx::try_launch_dsv41_lossless_prefill_dual_shexp_q5k(q, w, w + 2304 * 3520, x, out, lim, 64, 2304,
                                                                     5120), "shexp limit");
    expect(shx::try_launch_dsv41_lossless_prefill_dual_shexp_q5k(q, w, w, x, out, LIMIT, 64, 2304, 5120), "g==u");
    expect(shx::try_launch_dsv41_lossless_prefill_dual_shexp_q5k(q, w, w + 2304 * 3520, x, out, LIMIT, 8, 2304, 5120),
           "shexp M=8");
    expect(shx::try_launch_dsv41_lossless_prefill_dual_shexp_q5k(q, w, w + 2304 * 3520, x, out, LIMIT, 64, 2048, 5120),
           "shexp FF");
    expect(q8::try_launch_dsv41_lossless_prefill_wq_a_q8_0(q, w, x, out, 8), "q8 wq_a M=8");
    expect(q8::try_launch_dsv41_lossless_prefill_wq_a_q8_0(q, w + 1, x, out, 64), "q8 wq_a odd w");
    expect(q8::try_launch_dsv41_lossless_prefill_wq_a_q8_0(q, w, x, x + 64, 64), "q8 wq_a out in x");
    expect(q8::try_launch_dsv41_lossless_prefill_multirow_q8_0(q, w, x, out, 64, 1280, 5120), "q8 multi wq_a");
    const size_t rb6 = ggml_row_bytes(GGML_Q6_K, 1280);
    {
        kpf::ModeScope single(kpf::Mode::single);
        q8pf::ModeScope single8(q8pf::Mode::single);
        expect(pfs::try_launch_sliced_multirow_lossless(q, GGML_Q6_K, w, rb6, x, out, 64, 32768, 1280, true),
               "wrapper outside VerifyScope");
        VerifyScope vs;
        expect(pfs::try_launch_sliced_multirow_lossless(q, GGML_Q6_K, w, rb6 + 2, x, out, 64, 32768, 1280, true),
               "wrapper row bytes");
        expect(pfs::try_launch_sliced_multirow_lossless(ooo, GGML_Q6_K, w, rb6, x, out, 64, 32768, 1280, true),
               "wrapper ooo");
        expect(pfs::try_launch_sliced_multirow_lossless(q, GGML_Q5_K, w, ggml_row_bytes(GGML_Q5_K, 5120), x, out, 64,
                                                        1280, 5120, true), "wrapper q5 wq_a");
        expect(pfs::try_launch_sliced_multirow_lossless(q, GGML_Q8_0, w, ggml_row_bytes(GGML_Q8_0, 5120), x, out, 64,
                                                        1280, 5120, false), "wrapper q8 wq_a disabled");
        expect(pfs::try_launch_sliced_multirow_lossless(q, GGML_Q6_K, w, ggml_row_bytes(GGML_Q6_K, 5120), x, out, 8,
                                                        1280, 5120, true), "wrapper wq_a M=8");
        expect(pfs::try_launch_sliced_strided_woa_lossless(q, GGML_Q5_K, w, ggml_row_bytes(GGML_Q5_K, 4096), 4096,
                                                           8192, x, out, 64, true), "wrapper q5 woa standalone");
    }
    q.wait_and_throw();
    std::vector<float> host(on);
    q.memcpy(host.data(), out, host.size() * sizeof(float)).wait_and_throw();
    for (float v : host) {
        uint32_t b;
        std::memcpy(&b, &v, 4);
        require(b == UINT32_MAX, "rejected launch wrote output");
    }
    sycl::free(out, q);
    free_slot(q, s);
    std::printf("GUARDS rejected=%zu canary_intact=1\n", guards);
}

template<class Fn>
long long timed(sycl::queue& q, Fn&& fn) {
    q.wait_and_throw();
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    q.wait_and_throw();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

void abba(sycl::queue& q, int reps) {
    uint32_t* count = sycl::malloc_shared<uint32_t>(1, q);
    require(count != nullptr, "shared allocation");
    for (int fam = 0; fam < NFAM; ++fam) {
        const FamInfo& f = kFam[fam];
        const bool wqa = fam == Q8_WQA || fam == Q6_WQA;
        const size_t wb = wbytes(f, f.rows0) + wbytes(f, f.rows1);
        const int slots = int(std::max<size_t>(2, (RING_BYTES + wb - 1) / wb));
        std::vector<Slot> ring;
        for (int i = 0; i < slots; ++i) {
            ring.push_back(alloc_slot(q, f, true));
            gen_slot(q, f, ring.back(), uint32_t(0x5b00 + fam * 64 + i), 0);
        }
        q.wait_and_throw();
        const double ring_mib = double(wb) * slots / double(1 << 20);
        for (int M : ABBA_M) {
            VerifyScope vs;
            auto pass = [&](bool single, bool b) {
                q8pf::ModeScope m8(single ? q8pf::Mode::single : q8pf::Mode::legacy);
                kpf::ModeScope mk(single ? kpf::Mode::single : kpf::Mode::legacy);
                for (auto& s : ring) {
                    float* y0 = b ? s.b0 : s.a0;
                    float* y1 = b ? s.b1 : s.a1;
                    if (wqa && !single) wq_a_slices(q, fam, s.w0, s.x, y0, M);
                    else require(wrapper(q, fam, s.w0, s.w1, s.x, y0, y1, M), "ABBA launch");
                }
            };
            auto A = [&] { pass(false, false); };
            auto B = [&] { pass(true, true); };
            A();
            B();
            long long sa = 0, sb = 0;
            for (int rep = 0; rep < reps; ++rep) {
                const long long a1 = timed(q, A), b1 = timed(q, B), b2 = timed(q, B), a2 = timed(q, A);
                sa += a1 + a2;
                sb += b1 + b2;
                std::printf("ABBA family=%s M=%d slots=%d ring_mib=%.0f rep=%d A1_ns=%lld B1_ns=%lld B2_ns=%lld "
                            "A2_ns=%lld\n", f.name, M, slots, ring_mib, rep, a1, b1, b2, a2);
            }
            *count = 0;
            for (auto& s : ring) {
                q.parallel_for(sycl::range<1>(size_t(M) * f.y0),
                               Mismatch{reinterpret_cast<const uint32_t*>(s.a0), reinterpret_cast<const uint32_t*>(s.b0),
                                        count});
                if (f.y1)
                    q.parallel_for(sycl::range<1>(size_t(M) * f.y1),
                                   Mismatch{reinterpret_cast<const uint32_t*>(s.a1),
                                            reinterpret_cast<const uint32_t*>(s.b1), count});
            }
            q.wait_and_throw();
            require(*count == 0, "ABBA single launch != slices");
            const double per = double(slots) * 2 * reps;
            std::printf("SPEEDUP family=%s M=%d slots=%d A_us=%.3f B_us=%.3f SPEEDUP=%.4fx mismatches=0\n", f.name, M,
                        slots, double(sa) / per / 1e3, double(sb) / per / 1e3, double(sa) / double(sb));
            std::fflush(stdout);
        }
        for (auto& s : ring) free_slot(q, s);
        q.wait_and_throw();
    }
    sycl::free(count, q);
    for (int fam = 0; fam < NFAM; ++fam)
        for (int M : ABBA_M)
            std::printf("POLICY family=%s M=%d single=%d min_m=%d\n", kFam[fam].name, M, int(selected(fam, M)),
                        min_m(fam));
    std::printf("ABBA_DONE families=%d failures=0\n", NFAM);
}

void print_device(sycl::queue& q) {
    const auto dev = q.get_device();
    std::string pci = "unknown";
    if (dev.has(sycl::aspect::ext_intel_pci_address))
        pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    std::printf("DEVICE name=%s pci=%s local_mem=%zu\n", dev.get_info<sycl::info::device::name>().c_str(),
                pci.c_str(), size_t(dev.get_info<sycl::info::device::local_mem_size>()));
}
} // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    try {
        host_checks();
        std::printf("HOST checks=%zu failures=0\n", checks);
        if (mode != "--gpu" && mode != "--gpu-abba") {
            std::printf("SKIPPED GPU stages (pass --gpu or --gpu-abba)\n");
            return 0;
        }
        sycl::queue q{sycl::gpu_selector_v, sycl::property::queue::in_order()};
        print_device(q);
        if (mode == "--gpu") {
            guard_checks(q);
            parity(q);
        } else {
            const char* r = std::getenv("W21Z_ABBA_REPS");
            abba(q, std::max(1, r ? std::atoi(r) : 2));
        }
        q.wait_and_throw();
    } catch (const sycl::exception& e) {
        std::fprintf(stderr, "SYCL FAIL: %s\n", e.what());
        return 1;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
    std::printf("W21Z_%s_PASS\n", mode == "--gpu" ? "GPU" : "ABBA");
    return 0;
}
#endif
