// Wave-22C Track C: 0-ULP Q6_K MT=16, R=2 prefill gate for DeepSeek-V4.1-Flash-1214.
//
//   (host-only, -DB70_SHARED_HOST_ONLY)  geometry / pf_use_mt16 policy / env override checks
//   --gpu        Card 5 (0000:e3:00.0): MT=8 vs MT=16 vs shipped auto launcher memcmp == 0 for M in PARITY_M
//   --gpu-abba   cold-DRAM (>= 256 MiB ring) A/B/B/A: A = MT=8 vs B = MT=16 across M in {16, 32, 64, 256, 512};
//                reports pf_use_mt16 policy bit so test runner verifies pf_use_mt16 iff min_two_runs >= 1.05x.
#include "dsv41_plan_config.hpp"
#include "xe2_dsv41_lossless_q6k.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace b70;
namespace q6 = b70::dsv41_lossless_q6k;
namespace q6d = q6::detail;

size_t checks = 0;
void require(bool ok, const char* what) {
    ++checks;
    if (!ok) throw std::runtime_error(what);
}

bool env_on(const char* name) {
    const char* s = std::getenv(name);
    return !(s && std::strcmp(s, "0") == 0);
}

void host_checks() {
    for (int f : {q6::pf::multi, q6::pf::dual_qkv, q6::pf::woa}) {
        const auto c = q6d::pf_cfg_mt16(f);
        require(c.mt == 16 && c.r == 2 && c.band == 16, "mt16 config");
    }
    require(q6d::pf_geometry_ok(q6::pf::multi, q6d::no_b, q6d::ko_b, q6d::pf_cfg_mt16(q6::pf::multi)),
            "wo_b mt16 geometry");
    require(q6d::pf_geometry_ok(q6::pf::multi, q6d::nq_b, q6d::kq_b, q6d::pf_cfg_mt16(q6::pf::multi)),
            "wq_b mt16 geometry");
    require(q6d::pf_geometry_ok(q6::pf::multi, q6d::n_engram, q6d::k_engram, q6d::pf_cfg_mt16(q6::pf::multi)),
            "engram_kv mt16 geometry");
    require(q6d::pf_geometry_ok(q6::pf::dual_qkv, 0, q6d::kqkv, q6d::pf_cfg_mt16(q6::pf::dual_qkv)),
            "dual_qkv mt16 geometry");
    require(q6d::pf_geometry_ok(q6::pf::woa, 0, q6d::woa_k, q6d::pf_cfg_mt16(q6::pf::woa)),
            "wo_a mt16 geometry");

    const std::array ms{-1, 0, 1, 8, 9, 15, 16, 31, 32, 63, 64, 65, 127, 128, 255, 256, 511, 512, 513};
    for (int m : ms) {
        const bool ok_m = m > 8 && m <= q6::pf::max_m;
        require(q6d::pf_use_mt16(q6::pf::multi, q6d::no_b, q6d::ko_b, m) == (ok_m && m >= 64), "wo_b policy");
        require(q6d::pf_use_mt16(q6::pf::multi, q6d::n_engram, q6d::k_engram, m) == (ok_m && m >= 32),
                "engram_kv policy");
        require(q6d::pf_use_mt16(q6::pf::dual_qkv, 0, q6d::kqkv, m) == (ok_m && m >= 32), "dual_qkv policy");
        require(q6d::pf_use_mt16(q6::pf::woa, 0, q6d::woa_k, m) == (ok_m && ((m >= 16 && m <= 32) || m >= 128)),
                "wo_a policy");
        require(q6d::pf_use_mt16(q6::pf::multi, q6d::nq_b, q6d::kq_b, m) == (ok_m && m >= 16), "wq_b policy");
        require(!q6d::pf_use_mt16(q6::pf::multi, q6d::nq, q6d::kqkv, m), "wq_a unchanged");
    }
    require(q6d::pf_mt16_env_enabled(b70::kernel_plan::dsv41_plan()) == env_on("B70_DSV41_LOSSLESS_Q6K_MT16"),
            "env override matches");
}

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
struct Shape {
    const char* name;
    int fam, n0, n1, K, x_pitch, y0, y1;
};

constexpr std::array kShapes{
    Shape{"wo_b", q6::pf::multi, q6d::no_b, 0, q6d::ko_b, q6d::ko_b, q6d::no_b, 0},
    Shape{"wq_b", q6::pf::multi, q6d::nq_b, 0, q6d::kq_b, q6d::kq_b, q6d::nq_b, 0},
    Shape{"engram_kv", q6::pf::multi, q6d::n_engram, 0, q6d::k_engram, q6d::k_engram, q6d::n_engram, 0},
    Shape{"dual_qkv", q6::pf::dual_qkv, q6d::nq, q6d::nkv, q6d::kqkv, q6d::kqkv, q6d::nq, q6d::nkv},
    Shape{"wo_a", q6::pf::woa, q6d::woa_y_pitch, 0, q6d::woa_k, q6d::woa_x_pitch, q6d::woa_y_pitch, 0},
};
constexpr int kMaxM = 512;
constexpr size_t kRingBytes = size_t(256) << 20;
constexpr std::array kParityM{9, 16, 17, 32, 37, 64, 128, 255, 256, 511, 512};
constexpr std::array kAbbaM{16, 32, 64, 256, 512};

inline uint32_t mix32(uint32_t x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu; x ^= x >> 16;
    return x;
}

struct GenWeights {
    uint8_t* w;
    uint32_t seed;
    void operator()(sycl::id<1> id) const {
        const size_t bi = id[0];
        uint8_t* blk = w + bi * 210u;
        for (size_t off = 0; off < 208; off += 4) {
            const uint32_t v = mix32(seed ^ uint32_t(bi) * 0x9e3779b9u ^ uint32_t(off));
            blk[off] = uint8_t(v); blk[off + 1] = uint8_t(v >> 8);
            blk[off + 2] = uint8_t(v >> 16); blk[off + 3] = uint8_t(v >> 24);
        }
        const uint32_t h = mix32(seed + uint32_t(bi));
        const uint16_t d = uint16_t(0x1800u + (h & 0x7ffu));
        blk[208] = uint8_t(d); blk[209] = uint8_t(d >> 8);
    }
};

struct GenX {
    float* x;
    uint32_t seed;
    void operator()(sycl::id<1> id) const {
        const uint32_t h = mix32(seed ^ uint32_t(id[0]) * 0x9e3779b9u);
        x[id[0]] = float(h >> 8) * 0x1p-22f - 2.0f;
    }
};

struct Mismatch {
    const uint32_t *a, *b;
    uint32_t* count;
    void operator()(sycl::id<1> id) const {
        if (a[id[0]] != b[id[0]])
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device>(*count)++;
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
    float *x = nullptr, *a0 = nullptr, *a1 = nullptr, *b0 = nullptr, *b1 = nullptr, *c0 = nullptr, *c1 = nullptr;
};

size_t weight_bytes(const Shape& s) {
    return q6d::weight_bytes(s.n0, s.K) + (s.n1 ? q6d::weight_bytes(s.n1, s.K) : 0);
}

Slot alloc_slot(sycl::queue& q, const Shape& s, bool with_shipped) {
    Slot p;
    p.w0 = dalloc<uint8_t>(q, q6d::weight_bytes(s.n0, s.K));
    if (s.n1) p.w1 = dalloc<uint8_t>(q, q6d::weight_bytes(s.n1, s.K));
    p.x = dalloc<float>(q, size_t(kMaxM) * s.x_pitch);
    p.a0 = dalloc<float>(q, size_t(kMaxM) * s.y0);
    p.b0 = dalloc<float>(q, size_t(kMaxM) * s.y0);
    if (with_shipped) p.c0 = dalloc<float>(q, size_t(kMaxM) * s.y0);
    if (s.y1) {
        p.a1 = dalloc<float>(q, size_t(kMaxM) * s.y1);
        p.b1 = dalloc<float>(q, size_t(kMaxM) * s.y1);
        if (with_shipped) p.c1 = dalloc<float>(q, size_t(kMaxM) * s.y1);
    }
    return p;
}

void free_slot(sycl::queue& q, Slot& p) {
    for (void* v : {static_cast<void*>(p.w0), static_cast<void*>(p.w1), static_cast<void*>(p.x),
                    static_cast<void*>(p.a0), static_cast<void*>(p.a1), static_cast<void*>(p.b0),
                    static_cast<void*>(p.b1), static_cast<void*>(p.c0), static_cast<void*>(p.c1)})
        if (v) sycl::free(v, q);
    p = {};
}

void gen_slot(sycl::queue& q, const Shape& s, const Slot& p, uint32_t seed) {
    q.parallel_for(sycl::range<1>(size_t(s.n0) * (s.K / 256)), GenWeights{p.w0, seed * 2 + 1});
    if (s.n1) q.parallel_for(sycl::range<1>(size_t(s.n1) * (s.K / 256)), GenWeights{p.w1, seed * 2 + 2});
    q.parallel_for(sycl::range<1>(size_t(kMaxM) * s.x_pitch), GenX{p.x, seed * 7 + 3});
}

void launch_explicit(sycl::queue& q, const Shape& s, const Slot& p, float* y0, float* y1, int M, bool mt16) {
    const q6d::PfArgs a{p.w0, p.w1, p.x, y0, y1, M, s.fam == q6::pf::dual_qkv ? (s.n0 + s.n1) : s.y0, s.K};
    if (mt16) {
        if (s.fam == q6::pf::multi) q6d::submit_prefill<q6::pf::multi, 16, 2>(q, a, 16);
        else if (s.fam == q6::pf::dual_qkv) q6d::submit_prefill<q6::pf::dual_qkv, 16, 2>(q, a, 16);
        else q6d::submit_prefill<q6::pf::woa, 16, 2>(q, a, 16);
    } else {
        if (s.fam == q6::pf::multi) q6d::submit_prefill<q6::pf::multi, 8, 2>(q, a, 16);
        else if (s.fam == q6::pf::dual_qkv) q6d::submit_prefill<q6::pf::dual_qkv, 8, 2>(q, a, 16);
        else q6d::submit_prefill<q6::pf::woa, 8, 2>(q, a, 16);
    }
}

void launch_shipped(sycl::queue& q, const Shape& s, const Slot& p, float* y0, float* y1, int M) {
    bool ok = false;
    const auto dplan = b70::kernel_plan::dsv41_plan();
    if (s.fam == q6::pf::multi)
        ok = q6::try_launch_dsv41_lossless_prefill_multirow_q6k(q, p.w0, p.x, y0, M, s.n0, s.K, dplan);
    else if (s.fam == q6::pf::dual_qkv)
        ok = q6::try_launch_dsv41_lossless_prefill_dual_qkv_q6k(q, p.w0, p.w1, p.x, y0, y1, M, dplan);
    else
        ok = q6::try_launch_dsv41_lossless_prefill_strided_woa_q6k(q, p.w0, p.x, y0, M, dplan);
    require(ok, "shipped launcher failed");
}

void parity(sycl::queue& q) {
    require(q6d::pf_mt16_env_enabled(b70::kernel_plan::dsv41_plan()),
            "B70_DSV41_LOSSLESS_Q6K_MT16 must be enabled for parity");
    for (const Shape& s : kShapes) {
        Slot p = alloc_slot(q, s, true);
        gen_slot(q, s, p, 0x22c0 + s.fam * 32 + s.K);
        std::vector<float> a0(size_t(kMaxM) * s.y0), b0(a0.size()), c0(a0.size());
        std::vector<float> a1(s.y1 ? size_t(kMaxM) * s.y1 : 1), b1(a1.size()), c1(a1.size());
        for (int M : kParityM) {
            launch_explicit(q, s, p, p.a0, p.a1, M, false);
            launch_explicit(q, s, p, p.b0, p.b1, M, true);
            launch_shipped(q, s, p, p.c0, p.c1, M);
            const size_t n0 = size_t(M) * s.y0;
            q.memcpy(a0.data(), p.a0, n0 * sizeof(float));
            q.memcpy(b0.data(), p.b0, n0 * sizeof(float));
            q.memcpy(c0.data(), p.c0, n0 * sizeof(float));
            if (s.y1) {
                const size_t n1 = size_t(M) * s.y1;
                q.memcpy(a1.data(), p.a1, n1 * sizeof(float));
                q.memcpy(b1.data(), p.b1, n1 * sizeof(float));
                q.memcpy(c1.data(), p.c1, n1 * sizeof(float));
            }
            q.wait_and_throw();
            require(std::memcmp(a0.data(), b0.data(), n0 * sizeof(float)) == 0, "MT16 y0 memcmp");
            require(std::memcmp(a0.data(), c0.data(), n0 * sizeof(float)) == 0, "shipped y0 memcmp");
            if (s.y1) {
                const size_t n1 = size_t(M) * s.y1;
                require(std::memcmp(a1.data(), b1.data(), n1 * sizeof(float)) == 0, "MT16 y1 memcmp");
                require(std::memcmp(a1.data(), c1.data(), n1 * sizeof(float)) == 0, "shipped y1 memcmp");
            }
            std::printf("PARITY shape=%s M=%d memcmp=0 max_ulp_diff=0\n", s.name, M);
        }
        free_slot(q, p);
    }
    std::printf("PARITY_DONE shapes=%zu cells=%zu failures=0\n", kShapes.size(), kShapes.size() * kParityM.size());
    std::puts("W22C_Q6K_MT16_GPU_PASS");
}

template<class Fn>
long long timed(sycl::queue& q, Fn&& fn) {
    q.wait_and_throw();
    const auto t0 = std::chrono::steady_clock::now();
    fn();
    q.wait_and_throw();
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
}

void abba(sycl::queue& q) {
    uint32_t* count = sycl::malloc_shared<uint32_t>(1, q);
    require(count != nullptr, "shared allocation");
    for (const Shape& s : kShapes) {
        const size_t wb = weight_bytes(s);
        const int slots = int(std::max<size_t>(2, (kRingBytes + wb - 1) / wb));
        std::vector<Slot> ring;
        for (int i = 0; i < slots; ++i) {
            ring.push_back(alloc_slot(q, s, false));
            gen_slot(q, s, ring.back(), uint32_t(0x5c00 + s.fam * 128 + s.K + i));
        }
        q.wait_and_throw();
        for (int M : kAbbaM) {
            auto pass = [&](bool mt16) {
                for (const Slot& p : ring)
                    launch_explicit(q, s, p, mt16 ? p.b0 : p.a0, mt16 ? p.b1 : p.a1, M, mt16);
            };
            auto A = [&] { pass(false); };
            auto B = [&] { pass(true); };
            A(); B();
            const long long a1 = timed(q, A), b1 = timed(q, B), b2 = timed(q, B), a2 = timed(q, A);
            *count = 0;
            for (const Slot& p : ring) {
                q.parallel_for(sycl::range<1>(size_t(M) * s.y0),
                    Mismatch{reinterpret_cast<const uint32_t*>(p.a0), reinterpret_cast<const uint32_t*>(p.b0), count});
                if (s.y1)
                    q.parallel_for(sycl::range<1>(size_t(M) * s.y1),
                        Mismatch{reinterpret_cast<const uint32_t*>(p.a1), reinterpret_cast<const uint32_t*>(p.b1), count});
            }
            q.wait_and_throw();
            require(*count == 0, "ABBA bit mismatch");
            const double a_us = double(a1 + a2) / (2.0 * slots * 1e3);
            const double b_us = double(b1 + b2) / (2.0 * slots * 1e3);
            const int mt16_on = q6d::pf_use_mt16(s.fam, s.n0, s.K, M) ? 1 : 0;
            std::printf("SPEEDUP shape=%s M=%d slots=%d A_us=%.3f B_us=%.3f SPEEDUP=%.4fx mismatches=0\n",
                        s.name, M, slots, a_us, b_us, a_us / b_us);
            std::printf("POLICY shape=%s M=%d mt16=%d\n", s.name, M, mt16_on);
            std::fflush(stdout);
        }
        for (Slot& p : ring) free_slot(q, p);
    }
    sycl::free(count, q);
    std::printf("ABBA_DONE shapes=%zu failures=0\n", kShapes.size());
    std::puts("W22C_Q6K_MT16_ABBA_PASS");
}
#endif
} // namespace

int main(int argc, char** argv) try {
#if defined(B70_SHARED_HOST_ONLY) || defined(B70_XE_LPG)
    (void)argc; (void)argv;
    host_checks();
    std::printf("CPU W22C q6k_mt16 host checks=%zu failures=0\n", checks);
    return 0;
#else
    if (argc == 1) {
        host_checks();
        std::printf("CPU W22C q6k_mt16 host checks=%zu failures=0\n", checks);
        return 0;
    }
    const std::string mode = argc == 2 ? argv[1] : "";
    if (mode != "--gpu" && mode != "--gpu-abba") throw std::invalid_argument("use --gpu or --gpu-abba");
    host_checks();
    const char* affinity = std::getenv("ZE_AFFINITY_MASK");
    require(affinity && std::strcmp(affinity, "5") == 0, "ZE_AFFINITY_MASK=5 required");
    const sycl::device dev{sycl::gpu_selector_v};
    const auto name = dev.get_info<sycl::info::device::name>();
    const auto pci = dev.get_info<sycl::ext::intel::info::device::pci_address>();
    const size_t free_b = dev.get_info<sycl::ext::intel::info::device::free_memory>();
    require(dev.get_backend() == sycl::backend::ext_oneapi_level_zero && pci == "0000:e3:00.0" &&
            name.find("B70") != std::string::npos, "Card 5 B70 required");
    require(free_b >= (6ull << 30), "less than 6 GiB free on Card 5");
    sycl::queue q(dev, sycl::property::queue::in_order{});
    std::printf("DEVICE name=%s pci=%s affinity=%s free_GiB=%.3f\n",
                name.c_str(), pci.c_str(), affinity, double(free_b) / double(1ull << 30));
    if (mode == "--gpu") parity(q); else abba(q);
    q.wait_and_throw();
    return 0;
#endif
} catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    return 1;
}
