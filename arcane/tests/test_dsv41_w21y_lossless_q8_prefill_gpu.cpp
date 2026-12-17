// Wave-21Y Track A. Single-launch 0-ULP Q8_0 prefill (M > 8) for DeepSeek V4.1 (Unsloth 1214).
//
//   (host-only, -DB70_SHARED_HOST_ONLY)  validator / geometry / policy / plan checks
//   --gpu        independent M = 1 oracle == shipped M = 1 launchers (512 tokens), then the slice
//                wrappers (single launch) memcmp == 0 against it for M in PARITY_M, 4 data patterns,
//                all 6 families; legacy slices and the direct launchers spot-checked; argument guards.
//   --gpu-abba   cold-DRAM (>= 256 MiB ring of distinct weights) A/B/B/A: A = M = 8 slices,
//                B = single launch, every cell output-compared; prints SPEEDUP and the policy table.
//
// Only the Q8_0 header and the Q8-only slice header are compiled (no xe2_gemv.hpp).
#ifndef B70_DSV41_PF_SLICE_Q8_ONLY
#define B70_DSV41_PF_SLICE_Q8_ONLY 1
#endif
#include "deepseek41_lossless_prefill_slice.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70;
namespace q8 = b70::dsv41_lossless_q8_0;
namespace qd = b70::dsv41_lossless_q8_0::detail;
namespace pfs = b70::dsv41_lossless_pf_slice;
namespace q8pf = b70::dsv41_lossless_pf_slice::q8pf;

size_t checks = 0;
void require(bool ok, const char* what) {
    ++checks;
    if (!ok) throw std::runtime_error(what);
}

void* fake(uintptr_t p) { return reinterpret_cast<void*>(p); }

// ---------------------------------------------------------------------------
// Host checks (both builds).
// ---------------------------------------------------------------------------
void host_checks() {
    constexpr uintptr_t T = uintptr_t(1) << 40;  // far apart: max_m rows of any family fit between
    constexpr uintptr_t W = T, W2 = 2 * T, X = 3 * T, Y = 4 * T, Y2 = 5 * T;
    const int Ms[] = {9, 16, 17, 512, q8::pf::max_m};
    for (int M : Ms) {
        require(qd::valid_pf_multi_io(true, fake(W), fake(X), fake(Y), M, qd::nq_b, qd::kq_b), "multi ok");
        require(qd::valid_pf_multi_io(true, fake(W), fake(X), fake(Y), M, qd::no_b, qd::ko_b), "multi wo_b ok");
        require(qd::valid_pf_multi_io(true, fake(W), fake(X), fake(Y), M, qd::nsh, qd::ksh), "multi sh ok");
        require(qd::valid_pf_dual_qkv_io(true, fake(W), fake(W2), fake(X), fake(Y), fake(Y2), M), "qkv ok");
        require(qd::valid_pf_shexp_io(true, fake(W), fake(W2), fake(X), fake(Y), 10.0f, M, qd::ff, qd::kqkv),
                "shexp ok");
        require(qd::valid_pf_woa_io(true, fake(W), fake(X), fake(Y), M), "woa ok");
    }
    for (int M : {-1, 0, 1, 8, q8::pf::max_m + 1}) {
        require(!qd::valid_pf_multi_io(true, fake(W), fake(X), fake(Y), M, qd::nq_b, qd::kq_b), "multi M");
        require(!qd::valid_pf_dual_qkv_io(true, fake(W), fake(W2), fake(X), fake(Y), fake(Y2), M), "qkv M");
        require(!qd::valid_pf_shexp_io(true, fake(W), fake(W2), fake(X), fake(Y), 10.0f, M, qd::ff, qd::kqkv),
                "shexp M");
        require(!qd::valid_pf_woa_io(true, fake(W), fake(X), fake(Y), M), "woa M");
    }
    // Shapes outside the three multirow families (incl. wq_a / wkv: wkv runs launch_gemv_kpar at M = 1).
    for (auto nk : {std::array{1280, 5120}, std::array{512, 5120}, std::array{5120, 4096},
                    std::array{32768, 1281}, std::array{0, 1280}})
        require(!qd::valid_pf_multi_io(true, fake(W), fake(X), fake(Y), 64, nk[0], nk[1]), "multi shape");
    require(!qd::valid_pf_multi_io(false, fake(W), fake(X), fake(Y), 64, qd::nq_b, qd::kq_b), "in order");
    require(!qd::valid_pf_multi_io(true, nullptr, fake(X), fake(Y), 64, qd::nq_b, qd::kq_b), "null w");
    require(!qd::valid_pf_multi_io(true, fake(W + 1), fake(X), fake(Y), 64, qd::nq_b, qd::kq_b), "odd w");
    require(qd::valid_pf_multi_io(true, fake(W + 2), fake(X), fake(Y), 64, qd::nq_b, qd::kq_b), "w align 2");
    require(!qd::valid_pf_multi_io(true, fake(W), fake(X + 16), fake(Y), 64, qd::nq_b, qd::kq_b), "x align");
    require(!qd::valid_pf_multi_io(true, fake(W), fake(X), fake(Y + 32), 64, qd::nq_b, qd::kq_b), "y align");
    require(!qd::valid_pf_multi_io(true, fake(W), fake(X), fake(X + 64 * 1280 * 4 - 64), 64, qd::nq_b, qd::kq_b),
            "y overlaps x end");
    require(qd::valid_pf_multi_io(true, fake(W), fake(X), fake(X + 64 * 1280 * 4), 64, qd::nq_b, qd::kq_b),
            "y adjacent x");
    require(!qd::valid_pf_multi_io(true, fake(W), fake(W + 64), fake(Y), 64, qd::nq_b, qd::kq_b), "x in w");
    require(!qd::valid_pf_multi_io(true, fake(UINTPTR_MAX - 4095), fake(X), fake(Y), 64, qd::nq_b, qd::kq_b),
            "w overflow");
    require(!qd::valid_pf_dual_qkv_io(true, fake(W), fake(W), fake(X), fake(Y), fake(Y2), 64), "wq == wkv");
    require(!qd::valid_pf_dual_qkv_io(true, fake(W), fake(W2), fake(X), fake(Y), fake(Y + 64), 64), "qa/kv");
    for (float lim : {0.0f, -1.0f, std::numeric_limits<float>::quiet_NaN(),
                      std::numeric_limits<float>::infinity()})
        require(!qd::valid_pf_shexp_io(true, fake(W), fake(W2), fake(X), fake(Y), lim, 64, qd::ff, qd::kqkv),
                "shexp limit");
    require(!qd::valid_pf_shexp_io(true, fake(W), fake(W2), fake(X), fake(Y), 10.0f, 64, 2048, qd::kqkv), "FF");
    require(!qd::valid_pf_shexp_io(true, fake(W), fake(W2), fake(X), fake(Y), 10.0f, 64, qd::ff, 4096), "K");
    require(!qd::valid_pf_shexp_io(true, fake(W), fake(W), fake(X), fake(Y), 10.0f, 64, qd::ff, qd::kqkv), "g==u");
    require(!qd::valid_pf_woa_io(true, fake(W), fake(X), fake(X + 64), 64), "woa y in x");
    for (int f : {q8::pf::multi, q8::pf::dual_qkv, q8::pf::shexp, q8::pf::woa}) {
        const auto c = qd::pf_cfg(f);
        require(c.mt == 16 && (c.r == 2 || c.r == 4) && 2 * c.mt * c.kc * 4 <= 32768, "cfg");
    }

    // Policy: never at M <= 8, never with B70_VERIFY_CHUNK < 8, overrides honored.
    const int width = verify_chunk_width();
    set_verify_chunk_width(kVerifyChunkMax);
    for (auto f : {q8pf::Family::wq_b, q8pf::Family::wo_b, q8pf::Family::sh_down, q8pf::Family::wo_a,
                   q8pf::Family::shexp, q8pf::Family::dual_qkv}) {
        for (int M : {1, 8}) require(!q8pf::selected(f, M), "policy M <= 8");
        {
            q8pf::ModeScope single(q8pf::Mode::single);
            require(q8pf::selected(f, 9) && q8pf::selected(f, 512), "single override");
            {
                q8pf::ModeScope legacy(q8pf::Mode::legacy);
                require(!q8pf::selected(f, 512), "nested legacy");
            }
            require(q8pf::selected(f, 512), "scope restore");
            set_verify_chunk_width(4);
            require(!q8pf::selected(f, 512), "verify chunk control");
            set_verify_chunk_width(kVerifyChunkMax);
        }
        const int m = q8pf::min_m(f);
        if (m > 8) require(q8pf::selected(f, m) == (std::getenv("B70_DSV41_LOSSLESS_Q8_PF") == nullptr ||
                                                     std::strcmp(std::getenv("B70_DSV41_LOSSLESS_Q8_PF"), "0") != 0),
                           "auto at min_m");
        if (m > 9) require(!q8pf::selected(f, m - 1), "auto below min_m");
    }
    require(!q8pf::selected(q8pf::Family::none, 512), "none");
    require(q8pf::multi_family(32768, 1280) == q8pf::Family::wq_b &&
            q8pf::multi_family(5120, 8192) == q8pf::Family::wo_b &&
            q8pf::multi_family(5120, 2304) == q8pf::Family::sh_down &&
            q8pf::multi_family(1280, 5120) == q8pf::Family::none, "multi family");
    set_verify_chunk_width(width);

    // The slice plans keep their decode contracts (Q8 wkv-only shape and default-off Q8 dual QKV rejected).
    {
        VerifyScope vs;
        const size_t rb = ggml_row_bytes(GGML_Q8_0, 5120);
        auto* x = static_cast<const float*>(fake(X));
        require(!pfs::plan_multirow(true, GGML_Q8_0, fake(W), rb, x, static_cast<float*>(fake(Y)), 64, 512, 5120,
                                    true).total_rows, "plan multirow wkv");
        require(!pfs::plan_dual_qkv(true, GGML_Q8_0, GGML_Q8_0, fake(W), fake(W2), rb, rb, x,
                                    static_cast<float*>(fake(Y)), static_cast<float*>(fake(Y2)), 64, 1280, 512,
                                    5120).total_rows, "plan qkv default off");
#ifndef B70_XE_LPG
        require(pfs::plan_dual_qkv(true, GGML_Q8_0, GGML_Q8_0, fake(W), fake(W2), rb, rb, x,
                                   static_cast<float*>(fake(Y)), static_cast<float*>(fake(Y2)), 64, 1280, 512,
                                   5120, true).max_slice == 8, "plan qkv opt-in");
#endif
    }
    require(!pfs::plan_multirow(true, GGML_Q8_0, fake(W), ggml_row_bytes(GGML_Q8_0, 1280),
                                static_cast<const float*>(fake(X)), static_cast<float*>(fake(Y)), 64, 32768, 1280,
                                true).total_rows, "plan needs VerifyScope");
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
    std::printf("CPU W21Y host checks=%zu failures=0\n", checks);
    return 0;
}
#elif defined(B70_XE_LPG)
int main() {
    host_checks();
    sycl::queue q{sycl::property::queue::in_order()};
    require(!q8::try_launch_dsv41_lossless_prefill_multirow_q8_0(q, nullptr, nullptr, nullptr, 16, 32768, 1280),
            "lpg");
    std::printf("XE_LPG W21Y prefill disabled checks=%zu\n", checks);
    return 0;
}
#else
namespace {
// ---------------------------------------------------------------------------
// Families, data and the independent M = 1 oracle.
// ---------------------------------------------------------------------------
enum Fam { WQ_B, WO_B, SH_DOWN, WO_A, SHEXP, DUAL_QKV, NFAM };
struct FamInfo {
    const char* name;
    int rows0, rows1;   // weight rows of w0 / w1 (w1 = 0: none)
    int K, x_pitch;
    int y0, y1;         // output pitch of out0 / out1 (y1 = 0: none)
    q8pf::Family fam;
};
constexpr FamInfo kFam[NFAM] = {
    {"wq_b", 32768, 0, 1280, 1280, 32768, 0, q8pf::Family::wq_b},
    {"wo_b", 5120, 0, 8192, 8192, 5120, 0, q8pf::Family::wo_b},
    {"sh_down", 5120, 0, 2304, 2304, 5120, 0, q8pf::Family::sh_down},
    {"wo_a", 8192, 0, 4096, 32768, 8192, 0, q8pf::Family::wo_a},
    {"shexp", 2304, 2304, 5120, 5120, 2304, 0, q8pf::Family::shexp},
    {"dual_qkv", 1280, 512, 5120, 5120, 1280, 512, q8pf::Family::dual_qkv},
};
constexpr int MAXM = 512;
constexpr float LIMIT = 10.0f;
constexpr std::array PARITY_M{9, 16, 17, 32, 37, 64, 255, 256, 511, 512};
constexpr std::array ABBA_M{9, 16, 32, 64, 128, 256, 512};
constexpr size_t RING_BYTES = size_t(256) << 20;

inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}
inline uint32_t hash3(uint32_t seed, uint32_t a, uint32_t b) { return mix32(seed ^ mix32(a ^ mix32(b + 0x9e3779b9u))); }

auto props() {
    namespace oneapi = sycl::ext::oneapi::experimental;
    return oneapi::properties{sycl::ext::intel::experimental::grf_size<128>, oneapi::sub_group_size<16>};
}

// Scale modes: 0 normal (signed), 1 mixed subnormal / zero / normal / large.
struct GenWeights {
    uint8_t* w;
    uint32_t seed;
    int mode;
    void operator()(sycl::id<1> id) const {
        const uint32_t i = uint32_t(id[0]);
        const uint32_t h = hash3(seed, i, 0);
        uint16_t d = uint16_t(0x1800u + (h & 0x7ffu));
        if (mode == 1) {
            switch ((h >> 12) & 7u) {
                case 0: case 1: d = uint16_t(1u + (h & 0x3feu)); break;       // subnormal
                case 2: d = 0; break;                                          // +-0
                case 5: case 6: d = uint16_t(0x7000u + (h & 0x3ffu)); break;  // ~2^12..2^13
                case 7: d = 0x7bffu; break;                                    // 65504
                default: break;
            }
        }
        d = uint16_t(d | ((h >> 31) << 15));
        uint8_t* blk = w + size_t(i) * 34;
        blk[0] = uint8_t(d & 0xffu);
        blk[1] = uint8_t(d >> 8);
        for (int j = 0; j < 8; ++j) {
            const uint32_t r = hash3(seed, i, uint32_t(j + 1));
            for (int k = 0; k < 4; ++k) blk[2 + j * 4 + k] = uint8_t(r >> (8 * k));
        }
    }
};

// X modes: 0 uniform [-2, 2); 1 subnormal / tiny / +-0; 2 large +-2^16..2^24; 3 specials + negatives.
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
            v = sycl::bit_cast<float>(sign | ((127u + 16u + (h & 7u)) << 23) | ((h >> 3) & 0x7fffffu));
        } else {
            const uint32_t sel = (h >> 28) & 7u;
            v = sel == 0 ? 0x1p24f : sel == 1 ? -0x1p24f : sel == 2 ? 1.0f : sel == 3 ? -1.0f
              : sel == 4 ? -0.0f : -float(h & 0xffffu) * 0x1p-12f;
        }
        x[i] = v;
    }
};

struct Oracle {
    int fam;
    const uint8_t *w0, *w1;
    const float* x;
    float *y0, *y1;
    int rows, K, x_pitch, y0p, y1p, M;
    float limit;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return props(); }
    static float dot(const uint8_t* w, const float* x, int K, int lane) {
        float acc = 0.0f;
        for (int b = 0; b < K / 32; ++b) {
            const uint8_t* blk = w + size_t(b) * 34;
            const float d = f16_bits_to_f32(uint16_t(blk[0] | (uint16_t(blk[1]) << 8)));
            const float q0 = float(int8_t(blk[2 + lane * 2])), q1 = float(int8_t(blk[3 + lane * 2]));
            acc = mac(acc, d, q0 * x[b * 32 + lane * 2] + q1 * x[b * 32 + lane * 2 + 1]);
        }
        return acc;
    }
    static float dot_kpar8(const sycl::sub_group& sg, const uint8_t* w, const float* x, int K, int lane) {
        float s_acc[8];
        for (int s = 0; s < 8; ++s) {
            float acc = 0.0f;
            for (int b = s; b < K / 32; b += 8) {
                const uint8_t* blk = w + size_t(b) * 34;
                const float d = f16_bits_to_f32(uint16_t(blk[0] | (uint16_t(blk[1]) << 8)));
                const float w0 = float(int8_t(blk[2 + lane])), w1 = float(int8_t(blk[2 + lane + 16]));
                acc = mac(acc, d, w0 * x[b * 32 + lane] + w1 * x[b * 32 + lane + 16]);
            }
            s_acc[s] = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        }
        const float v = (lane < 8) ? s_acc[lane] : 0.0f;
        return sycl::reduce_over_group(sg, v, sycl::plus<float>()) + 0.0f;
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const size_t id = it.get_global_linear_id() / 16;
        const int row = int(id % size_t(rows)), tok = int(id / size_t(rows));
        if (tok >= M) return;
        const size_t rb = size_t(K / 32) * 34;
        const float* xr = x + size_t(tok) * x_pitch + (fam == WO_A ? size_t(row / 1024) * 4096 : 0);
        const uint8_t* wr = fam == DUAL_QKV && row >= 1280 ? w1 + size_t(row - 1280) * rb : w0 + size_t(row) * rb;
        float v = (fam == DUAL_QKV && row >= 1280)
                      ? dot_kpar8(sg, wr, xr, K, lane)
                      : (sycl::reduce_over_group(sg, dot(wr, xr, K, lane), sycl::plus<float>()) + 0.0f);
        if (fam == SHEXP) {
            const float u = sycl::reduce_over_group(sg, dot(w1 + size_t(row) * rb, xr, K, lane),
                                                    sycl::plus<float>()) + 0.0f;
            const float gg = sycl::fmin(v, limit);
            const float uu = sycl::fmax(-limit, sycl::fmin(u, limit));
            v = (gg / (1.0f + sycl::exp(-gg))) * uu;
        }
        if (lane != 0) return;
        if (fam == DUAL_QKV && row >= 1280) y1[size_t(tok) * y1p + (row - 1280)] = v;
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

size_t wbytes(int rows, int K) { return rows ? qd::weight_bytes(rows, K) : 0; }

void gen_slot(sycl::queue& q, const FamInfo& f, const Slot& s, uint32_t seed, int pattern) {
    const int smode = pattern == 1 || pattern == 2 ? 1 : 0;
    q.parallel_for(sycl::range<1>(size_t(f.rows0) * (f.K / 32)), GenWeights{s.w0, seed * 2 + 1, smode});
    if (f.rows1)
        q.parallel_for(sycl::range<1>(size_t(f.rows1) * (f.K / 32)), GenWeights{s.w1, seed * 2 + 2, smode});
    q.parallel_for(sycl::range<1>(size_t(MAXM) * f.x_pitch), GenX{s.x, seed * 7 + 3, pattern});
}

Slot alloc_slot(sycl::queue& q, const FamInfo& f, bool ab) {
    Slot s;
    s.w0 = dalloc<uint8_t>(q, wbytes(f.rows0, f.K));
    if (f.rows1) s.w1 = dalloc<uint8_t>(q, wbytes(f.rows1, f.K));
    s.x = dalloc<float>(q, size_t(MAXM) * f.x_pitch);
    s.a0 = dalloc<float>(q, size_t(MAXM) * f.y0 + 64);
    if (f.y1) s.a1 = dalloc<float>(q, size_t(MAXM) * f.y1 + 64);
    if (ab) {
        s.b0 = dalloc<float>(q, size_t(MAXM) * f.y0 + 64);
        if (f.y1) s.b1 = dalloc<float>(q, size_t(MAXM) * f.y1 + 64);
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

void oracle(sycl::queue& q, const FamInfo& f, int fam, const Slot& s, float* y0, float* y1, int M) {
    const int rows = f.rows0 + f.rows1 * (fam == DUAL_QKV);
    q.parallel_for(sycl::nd_range<1>(size_t(rows) * M * 16, 128),
                   Oracle{fam, s.w0, s.w1, s.x, y0, y1, rows, f.K, f.x_pitch, f.y0, f.y1, M, LIMIT});
}

// Shipped M = 1 launchers, one token per launch.
void shipped_m1(sycl::queue& q, int fam, const FamInfo& f, const Slot& s, float* y0, float* y1, int M) {
    for (int m = 0; m < M; ++m) {
        const float* x = s.x + size_t(m) * f.x_pitch;
        float* o0 = y0 + size_t(m) * f.y0;
        bool ok;
        if (fam == WO_A) ok = q8::launch_dsv41_lossless_strided_woa_1launch_q8_0(q, s.w0, x, o0, 1);
        else if (fam == SHEXP)
            ok = q8::try_launch_dsv41_lossless_dual_shexp_q8_0(q, s.w0, s.w1, x, o0, LIMIT, 1, qd::ff, qd::kqkv);
        else if (fam == DUAL_QKV)
            ok = q8::try_launch_dsv41_lossless_dual_qkv_q8_0(q, s.w0, s.w1, x, o0, y1 + size_t(m) * f.y1, 1);
        else ok = q8::try_launch_dsv41_lossless_multirow_q8_0(q, s.w0, x, o0, 1, f.rows0, f.K);
        require(ok, "shipped M=1 launcher declined");
    }
}

// The graph's call for this family (under the caller's VerifyScope / ModeScope).
bool wrapper(sycl::queue& q, int fam, const FamInfo& f, const uint8_t* w0, const uint8_t* w1, const float* x,
             float* y0, float* y1, int M) {
    const size_t rb = ggml_row_bytes(GGML_Q8_0, f.K);
    switch (fam) {
        case WO_A:
            return pfs::try_launch_sliced_strided_woa_lossless(q, GGML_Q8_0, w0, rb, f.K, f.y0, x, y0, M, true);
        case SHEXP:
            return pfs::try_launch_sliced_dual_shexp_lossless(q, GGML_Q8_0, GGML_Q8_0, w0, w1, rb, rb, x, y0, LIMIT,
                                                              M, qd::ff, qd::kqkv, true);
        case DUAL_QKV:
            return pfs::try_launch_sliced_dual_qkv_lossless(q, GGML_Q8_0, GGML_Q8_0, w0, w1, rb, rb, x, y0, y1, M,
                                                            qd::nq, qd::nkv, qd::kqkv, true);
        default:
            return pfs::try_launch_sliced_multirow_lossless(q, GGML_Q8_0, w0, rb, x, y0, M, f.rows0, f.K, true);
    }
}

bool direct(sycl::queue& q, int fam, const FamInfo& f, const Slot& s, float* y0, float* y1, int M) {
    switch (fam) {
        case WO_A: return q8::try_launch_dsv41_lossless_prefill_strided_woa_q8_0(q, s.w0, s.x, y0, M);
        case SHEXP:
            return q8::try_launch_dsv41_lossless_prefill_dual_shexp_q8_0(q, s.w0, s.w1, s.x, y0, LIMIT, M, qd::ff,
                                                                          qd::kqkv);
        case DUAL_QKV: return q8::try_launch_dsv41_lossless_prefill_dual_qkv_q8_0(q, s.w0, s.w1, s.x, y0, y1, M);
        default: return q8::try_launch_dsv41_lossless_prefill_multirow_q8_0(q, s.w0, s.x, y0, M, f.rows0, f.K);
    }
}

// ---------------------------------------------------------------------------
// --gpu: parity and guards.
// ---------------------------------------------------------------------------
struct Host {
    sycl::queue& q;
    float* p;
    size_t n;
    Host(sycl::queue& queue, size_t count) : q(queue), p(sycl::malloc_host<float>(count, queue)), n(count) {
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
        for (int pattern = 0; pattern < 4; ++pattern) {
            gen_slot(q, f, s, uint32_t(0x21a0 + fam * 16 + pattern), pattern);
            // Oracle (a*) vs shipped M = 1 (b*): all 512 tokens.
            oracle(q, f, fam, s, s.a0, s.a1, MAXM);
            shipped_m1(q, fam, f, s, s.b0, s.b1, MAXM);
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
                q8pf::ModeScope mode(q8pf::Mode::single);
                for (int M : PARITY_M)
                    run("single", M, [&](int m) { return wrapper(q, fam, f, s.w0, s.w1, s.x, s.b0, s.b1, m); });
            }
            {
                q8pf::ModeScope mode(q8pf::Mode::legacy);
                run("legacy", 37, [&](int m) { return wrapper(q, fam, f, s.w0, s.w1, s.x, s.b0, s.b1, m); });
            }
            run("direct", 255, [&](int m) { return direct(q, fam, f, s, s.b0, s.b1, m); });
        }
        free_slot(q, s);
    }
    std::printf("GPU 0-ULP parity_cases=%zu floats=%zu failures=0\n", parity_cases, parity_floats);
}

void guard_checks(sycl::queue& q) {
    // Small canary-filled buffers: a rejected call must submit nothing.
    const FamInfo& f = kFam[WQ_B];
    Slot s = alloc_slot(q, f, false);
    float* out = dalloc<float>(q, size_t(MAXM) * 32768 + 64);
    q.memset(out, 0xff, (size_t(MAXM) * 32768 + 64) * sizeof(float)).wait_and_throw();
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
    expect(q8::try_launch_dsv41_lossless_prefill_multirow_q8_0(q, w, x, out, 8, 32768, 1280), "M=8");
    expect(q8::try_launch_dsv41_lossless_prefill_multirow_q8_0(q, w, x, out, 0, 32768, 1280), "M=0");
    expect(q8::try_launch_dsv41_lossless_prefill_multirow_q8_0(q, w, x, out, -9, 32768, 1280), "M<0");
    expect(q8::try_launch_dsv41_lossless_prefill_multirow_q8_0(q, w, x, out, q8::pf::max_m + 1, 32768, 1280),
           "M>max");
    expect(q8::try_launch_dsv41_lossless_prefill_multirow_q8_0(q, w, x, out, 64, 1280, 5120), "wq_a shape");
    expect(q8::try_launch_dsv41_lossless_prefill_multirow_q8_0(q, w, x, out, 64, 512, 5120), "wkv shape");
    expect(q8::try_launch_dsv41_lossless_prefill_multirow_q8_0(q, nullptr, x, out, 64, 32768, 1280), "null w");
    expect(q8::try_launch_dsv41_lossless_prefill_multirow_q8_0(q, w, nullptr, out, 64, 32768, 1280), "null x");
    expect(q8::try_launch_dsv41_lossless_prefill_multirow_q8_0(q, w, x, nullptr, 64, 32768, 1280), "null out");
    expect(q8::try_launch_dsv41_lossless_prefill_multirow_q8_0(q, w + 1, x, out, 64, 32768, 1280), "odd w");
    expect(q8::try_launch_dsv41_lossless_prefill_multirow_q8_0(q, w, x + 4, out, 64, 32768, 1280), "x align");
    expect(q8::try_launch_dsv41_lossless_prefill_multirow_q8_0(q, w, x, out + 4, 64, 32768, 1280), "out align");
    expect(q8::try_launch_dsv41_lossless_prefill_multirow_q8_0(q, w, x, x + 1280 * 16, 64, 32768, 1280), "out in x");
    expect(q8::try_launch_dsv41_lossless_prefill_multirow_q8_0(q, w, x, reinterpret_cast<float*>(w + 64), 64, 32768,
                                                               1280), "out in w");
    expect(q8::try_launch_dsv41_lossless_prefill_multirow_q8_0(q, w, reinterpret_cast<float*>(w + 64), out, 64, 32768,
                                                               1280), "x in w");
    expect(q8::try_launch_dsv41_lossless_prefill_multirow_q8_0(ooo, w, x, out, 64, 32768, 1280), "out of order");
    expect(q8::try_launch_dsv41_lossless_prefill_strided_woa_q8_0(q, w, x, out, 8), "woa M=8");
    expect(q8::try_launch_dsv41_lossless_prefill_strided_woa_q8_0(q, w, x, x + 64, 9), "woa out in x");
    expect(q8::try_launch_dsv41_lossless_prefill_strided_woa_q8_0(ooo, w, x, out, 64), "woa ooo");
    expect(q8::try_launch_dsv41_lossless_prefill_dual_qkv_q8_0(q, w, w, x, out, out + 1280 * 64, 64), "wq == wkv");
    expect(q8::try_launch_dsv41_lossless_prefill_dual_qkv_q8_0(q, w, w + 1280 * 5440, x, out, out + 64, 64),
           "qa overlaps kv");
    expect(q8::try_launch_dsv41_lossless_prefill_dual_qkv_q8_0(q, w, w + 1280 * 5440, x, out, nullptr, 64), "null kv");
    expect(q8::try_launch_dsv41_lossless_prefill_dual_qkv_q8_0(q, w, w + 1280 * 5440, x, out, out + 1280 * 64, 8),
           "qkv M=8");
    for (float lim : {0.0f, -2.0f, std::numeric_limits<float>::quiet_NaN(), std::numeric_limits<float>::infinity()})
        expect(q8::try_launch_dsv41_lossless_prefill_dual_shexp_q8_0(q, w, w + 2304 * 5440, x, out, lim, 64, 2304,
                                                                      5120), "shexp limit");
    expect(q8::try_launch_dsv41_lossless_prefill_dual_shexp_q8_0(q, w, w, x, out, LIMIT, 64, 2304, 5120), "gate==up");
    expect(q8::try_launch_dsv41_lossless_prefill_dual_shexp_q8_0(q, w, w + 2304 * 5440, x, out, LIMIT, 64, 2048,
                                                                  5120), "shexp FF");
    expect(q8::try_launch_dsv41_lossless_prefill_dual_shexp_q8_0(q, w, w + 2304 * 5440, x, out, LIMIT, 64, 2304,
                                                                  4096), "shexp K");
    // Slice wrappers: the plan's VerifyScope / M > 8 contracts come first.
    const size_t rb = ggml_row_bytes(GGML_Q8_0, 1280);
    {
        q8pf::ModeScope single(q8pf::Mode::single);
        expect(pfs::try_launch_sliced_multirow_lossless(q, GGML_Q8_0, w, rb, x, out, 64, 32768, 1280, true),
               "wrapper outside VerifyScope");
        VerifyScope vs;
        expect(pfs::try_launch_sliced_multirow_lossless(q, GGML_Q8_0, w, rb, x, out, 8, 32768, 1280, true),
               "wrapper M=8");
        expect(pfs::try_launch_sliced_multirow_lossless(q, GGML_Q8_0, w, rb, x, out, 64, 32768, 1280, false),
               "wrapper q8 disabled");
        expect(pfs::try_launch_sliced_multirow_lossless(q, GGML_Q8_0, w, rb, x, out, 64, 1280, 5120, true),
               "wrapper wq_a shape");
        expect(pfs::try_launch_sliced_multirow_lossless(q, GGML_Q8_0, w, rb + 2, x, out, 64, 32768, 1280, true),
               "wrapper row bytes");
        expect(pfs::try_launch_sliced_multirow_lossless(ooo, GGML_Q8_0, w, rb, x, out, 64, 32768, 1280, true),
               "wrapper ooo");
        expect(pfs::try_launch_sliced_dual_qkv_lossless(q, GGML_Q8_0, GGML_Q8_0, w, w + 1280 * 5440,
                                                        ggml_row_bytes(GGML_Q8_0, 5120),
                                                        ggml_row_bytes(GGML_Q8_0, 5120), x, out, out + 1280 * 64, 64,
                                                        1280, 512, 5120, false), "wrapper qkv default off");
    }
    q.wait_and_throw();
    std::vector<float> host(size_t(MAXM) * 32768 + 64);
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

// ---------------------------------------------------------------------------
// --gpu-abba: cold-DRAM ring A/B/B/A.
// ---------------------------------------------------------------------------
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
        const size_t wb = wbytes(f.rows0, f.K) + wbytes(f.rows1, f.K);
        const int slots = int(std::max<size_t>(2, (RING_BYTES + wb - 1) / wb));
        std::vector<Slot> ring;
        for (int i = 0; i < slots; ++i) {
            ring.push_back(alloc_slot(q, f, true));
            gen_slot(q, f, ring.back(), uint32_t(0x5a00 + fam * 64 + i), 0);
        }
        q.wait_and_throw();
        const double ring_mib = double(wb) * slots / double(1 << 20);
        for (int M : ABBA_M) {
            VerifyScope vs;
            auto pass = [&](q8pf::Mode mode, bool b) {
                q8pf::ModeScope scope(mode);
                for (auto& s : ring)
                    require(wrapper(q, fam, f, s.w0, s.w1, s.x, b ? s.b0 : s.a0, b ? s.b1 : s.a1, M), "ABBA launch");
            };
            auto A = [&] { pass(q8pf::Mode::legacy, false); };
            auto B = [&] { pass(q8pf::Mode::single, true); };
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
            require(*count == 0, "ABBA single launch != M=8 slices");
            const double per = double(slots) * 2 * reps;
            std::printf("SPEEDUP family=%s M=%d slots=%d A_us=%.3f B_us=%.3f SPEEDUP=%.4fx mismatches=0\n", f.name, M,
                        slots, double(sa) / per / 1e3, double(sb) / per / 1e3, double(sa) / double(sb));
        }
        for (auto& s : ring) free_slot(q, s);
        q.wait_and_throw();
    }
    sycl::free(count, q);
    for (int fam = 0; fam < NFAM; ++fam)
        for (int M : ABBA_M)
            std::printf("POLICY family=%s M=%d single=%d min_m=%d\n", kFam[fam].name, M,
                        int(q8pf::selected(kFam[fam].fam, M)), q8pf::min_m(kFam[fam].fam));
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
            const char* r = std::getenv("W21Y_ABBA_REPS");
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
    std::printf("W21Y_%s_PASS\n", mode == "--gpu" ? "GPU" : "ABBA");
    return 0;
}
#endif
