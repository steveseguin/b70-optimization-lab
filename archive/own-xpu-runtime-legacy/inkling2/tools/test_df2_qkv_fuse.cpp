// test_df2_qkv_fuse.cpp: GPU + CPU 0-ULP bit-exactness and fail-closed resource/QkvPlan verification for
// Mega-Win #58B (src/df2_qkv_fuse.hpp — Fused DFlash2 Q+K+V Row-Dispatched FP16-DPAS Q8_0 Projection).
//
// Coverage:
//   - Fail-closed QkvPlan::make validation (dims, KS=8 divisibility, INT_MAX grid overflow, null/alignment
//     32/16/4 B, short capacities, byte-size overflow, 64-bit address wrap, pairwise Yq/Yk/Yv & Y-vs-input overlap).
//   - Strict oneAPI 2026.1 0 B private & 0 B spill gate on df2qkv::DspFfnQkvRegK<8> (+ incumbent readout).
//   - Fail-closed live Sysman free VRAM preflight.
//   - Raw uint32_t 0-ULP GPU-vs-GPU bit-exactness across ALL 3 outputs (Yq, Yk, Yv) vs live 3 x dspreg::launch_ks<8>
//     AND independent CPU df2qkv::host_ref::eval across:
//       * Production DFlash2 shape (Nq=4096, Nk=1024, Nv=1024, K=2304)
//       * Small edge shapes (16, 16, 16, K=256) and (48, 32, 64, K=512)
//       * Exact integer/pow2 case (64, 32, 48, K=256) with 0-ULP bit-exactness against BOTH GPU ref & CPU host_ref
//       * Signed zeros (-0.0h / +0.0h), subnormals (0x0001h / 0x8001h), and large finite values (64, 32, 48, K=256)
//       * Distinct finite non-NaN physical leading & trailing guard rings verified bit-exact on BOTH ref & cand
//   - Direct sycl::aligned_alloc_device / sycl::free, single shared skip_free, wait_checked / wait_event_checked,
//     QueueDrainGuard, explicit inner cleanup scope before return.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "../src/device.hpp"
#include "../src/df2_qkv_fuse.hpp"

using namespace ink;
namespace qkv = ink::df2qkv;

namespace {

constexpr size_t GUARD_EL = 32u;
constexpr uint32_t POISON_A = 0x41234567u; // distinct finite non-NaN
constexpr uint32_t POISON_B = 0x41765432u; // distinct finite non-NaN

uint32_t fbits(float v) noexcept { return std::bit_cast<uint32_t>(v); }

uint64_t fnv1a_u64(const void *p, size_t n, uint64_t h = 14695981039346656037ull) noexcept {
    const auto *b = static_cast<const uint8_t *>(p);
    for (size_t i = 0; i < n; ++i) {
        h ^= b[i];
        h *= 1099511628211ull;
    }
    return h;
}

void check_not_poisoned(const bool *skip_free) {
    if (skip_free && *skip_free) {
        throw std::runtime_error("aborted after prior queue drain failure");
    }
}

void wait_checked(sycl::queue &q, bool *skip_free) {
    try { q.wait_and_throw(); }
    catch (...) { if (skip_free) *skip_free = true; throw; }
}

void wait_event_checked(sycl::event ev, bool *skip_free) {
    try { ev.wait_and_throw(); }
    catch (...) { if (skip_free) *skip_free = true; throw; }
}

struct QueueDrainGuard {
    sycl::queue &q;
    bool *skip_free = nullptr;
    ~QueueDrainGuard() noexcept {
        try { wait_checked(q, skip_free); }
        catch (...) {}
    }
};

template <class T>
struct DevBuf {
    sycl::queue *q = nullptr;
    T *ptr = nullptr;
    size_t count = 0;
    bool *skip_free = nullptr;

    DevBuf() = default;
    DevBuf(sycl::queue &qq, size_t n, bool *sf = nullptr) : q(&qq), count(n), skip_free(sf) {
        const size_t alloc_n = std::max<size_t>(1u, n);
        if (alloc_n > SIZE_MAX / sizeof(T)) throw std::overflow_error("DevBuf: size overflow");
        ptr = static_cast<T *>(sycl::aligned_alloc_device(64u, alloc_n * sizeof(T), qq));
        if (!ptr) throw std::bad_alloc();
    }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : q(o.q), ptr(o.ptr), count(o.count), skip_free(o.skip_free) {
        o.q = nullptr; o.ptr = nullptr; o.count = 0; o.skip_free = nullptr;
    }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) {
            reset();
            q = o.q; ptr = o.ptr; count = o.count; skip_free = o.skip_free;
            o.q = nullptr; o.ptr = nullptr; o.count = 0; o.skip_free = nullptr;
        }
        return *this;
    }
    void reset() noexcept {
        if (q && ptr) {
            bool can_free = !(skip_free && *skip_free);
            if (can_free) {
                try { wait_checked(*q, skip_free); }
                catch (...) { can_free = false; }
            }
            if (can_free) {
                try { sycl::free(ptr, *q); } catch (...) {}
            }
        }
        q = nullptr; ptr = nullptr; count = 0; skip_free = nullptr;
    }
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t size() const noexcept { return count; }
};

template <class T>
void upload_sync(sycl::queue &q, T *dst, const T *src, size_t n, bool *skip_free) {
    if (n == 0u) return;
    wait_event_checked(q.memcpy(dst, src, n * sizeof(T)), skip_free);
}

template <class T>
void download_sync(sycl::queue &q, T *dst, const T *src, size_t n, bool *skip_free) {
    if (n == 0u) return;
    wait_event_checked(q.memcpy(dst, src, n * sizeof(T)), skip_free);
}

void fill_dev_u32_f32(sycl::queue &q, float *dst, size_t n, uint32_t bits, bool *skip_free) {
    if (n == 0u) return;
    wait_event_checked(q.fill<uint32_t>(reinterpret_cast<uint32_t *>(dst), bits, n), skip_free);
}

template <class KN>
std::optional<std::pair<size_t, size_t>> query_kernel_spill(Device &d, const char *label) {
    try {
        const sycl::kernel_id id = sycl::get_kernel_id<KN>();
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
        const sycl::kernel k = kb.get_kernel(id);
        unsigned nargs = 0;
        try { nargs = k.get_info<sycl::info::kernel::num_args>(); } catch (...) {}
        const size_t priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
        if (!d.dev.has(sycl::aspect::ext_intel_spill_memory_size)) {
            std::printf("[resource] %-38s args=%2u  private=%4zu B  spill=UNSUPPORTED\n", label, nargs, priv);
            return std::nullopt;
        }
        const size_t spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("[resource] %-38s args=%2u  private=%4zu B  spill=%zu B\n", label, nargs, priv, spill);
        return std::pair<size_t, size_t>{priv, spill};
    } catch (const std::exception &e) {
        std::fprintf(stderr, "[resource] %-38s query_err=%s\n", label, e.what());
        return std::nullopt;
    }
}

struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) noexcept : s(seed ? seed : 0x9E3779B97F4A7C15ull) {}
    uint32_t next_u32() noexcept {
        uint64_t x = s;
        x ^= x << 13; x ^= x >> 7; x ^= x << 17;
        s = x;
        return static_cast<uint32_t>(x >> 32);
    }
    float next_f32(float lo = -1.5f, float hi = 1.5f) noexcept {
        const float u = static_cast<float>(next_u32() & 0xFFFFFFu) * (1.0f / 16777216.0f);
        return lo + (hi - lo) * u;
    }
    int8_t next_i8(int lo = -127, int hi = 127) noexcept {
        const uint32_t span = static_cast<uint32_t>(hi - lo + 1);
        return static_cast<int8_t>(lo + static_cast<int>(next_u32() % span));
    }
};

enum class Pattern {
    Random,
    ExactInt,
    SignedZero,
    Subnormal,
    LargeFinite,
};

std::vector<uint8_t> make_repacked_w(int N, int K, Pattern pat, uint64_t seed) {
    const int KB = K / dspreg::TILE_K;
    const size_t raw_bytes = static_cast<size_t>(N) * static_cast<size_t>(KB) * dspreg::GGUF_Q8_BLK_BYTES;
    const size_t rep_bytes = dspreg::repack_q8_bytes(N, K);
    std::vector<uint8_t> raw(raw_bytes);
    std::vector<uint8_t> rep(rep_bytes);
    Rng rng(seed);

    for (int r = 0; r < N; ++r) {
        for (int b = 0; b < KB; ++b) {
            uint8_t *blk = raw.data() + (static_cast<size_t>(r) * KB + b) * dspreg::GGUF_Q8_BLK_BYTES;
            uint16_t d_bits = 0;
            switch (pat) {
            case Pattern::Random:
                d_bits = dspreg::f32_to_f16_bits(rng.next_f32(-0.04f, 0.04f));
                break;
            case Pattern::ExactInt:
                // Exact power-of-two scale (0.5f or -0.5f) and small int8 codes in [-3, 3]
                d_bits = dspreg::f32_to_f16_bits((rng.next_u32() & 1u) ? 0.5f : -0.5f);
                break;
            case Pattern::SignedZero:
                d_bits = (rng.next_u32() & 1u) ? 0x8000u : 0x0000u; // -0.0h / +0.0h
                break;
            case Pattern::Subnormal:
                // Tiny subnormal FP16 scale
                d_bits = static_cast<uint16_t>(((rng.next_u32() & 1u) ? 0x8000u : 0x0000u) |
                                               (1u + (rng.next_u32() % 15u)));
                break;
            case Pattern::LargeFinite:
                // Moderate-large finite scale so FP16 dequantized weights stay well below 65504
                d_bits = dspreg::f32_to_f16_bits((rng.next_u32() & 1u) ? 4.0f : -4.0f);
                break;
            }
            blk[0] = static_cast<uint8_t>(d_bits & 0xFFu);
            blk[1] = static_cast<uint8_t>((d_bits >> 8) & 0xFFu);
            for (int c = 0; c < 32; ++c) {
                int8_t q = 0;
                switch (pat) {
                case Pattern::Random: q = rng.next_i8(-127, 127); break;
                case Pattern::ExactInt: q = rng.next_i8(-3, 3); break;
                case Pattern::SignedZero: q = rng.next_i8(-4, 4); break;
                case Pattern::Subnormal: q = rng.next_i8(-16, 16); break;
                case Pattern::LargeFinite: q = rng.next_i8(-64, 64); break;
                }
                blk[2 + c] = static_cast<uint8_t>(q);
            }
        }
    }
    dspreg::repack_from_gguf_q8(raw.data(), raw.size(), rep.data(), rep.size(), N, K, 1);
    return rep;
}

std::vector<uint16_t> make_x_f16(int K, Pattern pat, uint64_t seed) {
    const size_t n = static_cast<size_t>(qkv::SLOTS) * static_cast<size_t>(K);
    std::vector<uint16_t> x(n);
    Rng rng(seed);
    for (size_t i = 0; i < n; ++i) {
        switch (pat) {
        case Pattern::Random:
            x[i] = dspreg::f32_to_f16_bits(rng.next_f32(-1.5f, 1.5f));
            break;
        case Pattern::ExactInt: {
            const int v = static_cast<int>(rng.next_u32() % 5u) - 2; // {-2, -1, 0, 1, 2}
            x[i] = dspreg::f32_to_f16_bits(static_cast<float>(v));
            break;
        }
        case Pattern::SignedZero:
            x[i] = (rng.next_u32() & 1u) ? 0x8000u : 0x0000u;
            break;
        case Pattern::Subnormal:
            x[i] = static_cast<uint16_t>(((rng.next_u32() & 1u) ? 0x8000u : 0x0000u) |
                                         (1u + (rng.next_u32() % 31u)));
            break;
        case Pattern::LargeFinite:
            x[i] = dspreg::f32_to_f16_bits((rng.next_u32() & 1u) ? 16.0f : -16.0f);
            break;
        }
    }
    return x;
}

void test_plan_validation(int &checks, int &failures) {
    auto ok = [&](bool cond, const char *what) {
        ++checks;
        if (!cond) { ++failures; std::fprintf(stderr, "PLAN_FAIL: %s\n", what); }
    };
    auto must_throw = [&](auto &&fn, const char *what) {
        ++checks;
        try {
            fn();
            ++failures;
            std::fprintf(stderr, "PLAN_FAIL (expected invalid_argument): %s\n", what);
        } catch (const std::invalid_argument &) {
        } catch (const std::exception &e) {
            ++failures;
            std::fprintf(stderr, "PLAN_FAIL (wrong exc '%s'): %s\n", e.what(), what);
        }
    };

    constexpr int NQ = 32, NK = 16, NV = 48, K = 256;
    alignas(64) std::vector<uint8_t> wq(dspreg::repack_q8_bytes(NQ, K) + 64u);
    alignas(64) std::vector<uint8_t> wk(dspreg::repack_q8_bytes(NK, K) + 64u);
    alignas(64) std::vector<uint8_t> wv(dspreg::repack_q8_bytes(NV, K) + 64u);
    alignas(64) std::vector<uint16_t> x(static_cast<size_t>(qkv::SLOTS) * K + 32u);
    alignas(64) std::vector<float> yq(static_cast<size_t>(qkv::SLOTS) * NQ + 32u);
    alignas(64) std::vector<float> yk(static_cast<size_t>(qkv::SLOTS) * NK + 32u);
    alignas(64) std::vector<float> yv(static_cast<size_t>(qkv::SLOTS) * NV + 32u);

    auto align_up = [](uintptr_t p, size_t a) -> uintptr_t { return (p + (a - 1u)) & ~(a - 1u); };
    const uint8_t *pwq = reinterpret_cast<const uint8_t *>(align_up(reinterpret_cast<uintptr_t>(wq.data()), 32u));
    const uint8_t *pwk = reinterpret_cast<const uint8_t *>(align_up(reinterpret_cast<uintptr_t>(wk.data()), 32u));
    const uint8_t *pwv = reinterpret_cast<const uint8_t *>(align_up(reinterpret_cast<uintptr_t>(wv.data()), 32u));
    const uint16_t *px = reinterpret_cast<const uint16_t *>(align_up(reinterpret_cast<uintptr_t>(x.data()), 16u));
    float *pyq = reinterpret_cast<float *>(align_up(reinterpret_cast<uintptr_t>(yq.data()), 16u));
    float *pyk = reinterpret_cast<float *>(align_up(reinterpret_cast<uintptr_t>(yk.data()), 16u));
    float *pyv = reinterpret_cast<float *>(align_up(reinterpret_cast<uintptr_t>(yv.data()), 16u));

    auto base = [&]() {
        qkv::QkvSpec s{};
        s.Nq = NQ; s.Nk = NK; s.Nv = NV; s.K = K;
        s.Wq = pwq; s.wq_bytes = dspreg::repack_q8_bytes(NQ, K);
        s.Wk = pwk; s.wk_bytes = dspreg::repack_q8_bytes(NK, K);
        s.Wv = pwv; s.wv_bytes = dspreg::repack_q8_bytes(NV, K);
        s.X = px; s.x_elems = static_cast<size_t>(qkv::SLOTS) * K;
        s.Yq = pyq; s.yq_elems = static_cast<size_t>(qkv::SLOTS) * NQ;
        s.Yk = pyk; s.yk_elems = static_cast<size_t>(qkv::SLOTS) * NK;
        s.Yv = pyv; s.yv_elems = static_cast<size_t>(qkv::SLOTS) * NV;
        return s;
    };

    {
        const qkv::QkvPlan p = qkv::QkvPlan::make(base());
        ok(p.wgs_q() == 2 && p.wgs_k() == 1 && p.wgs_v() == 3 && p.nwg() == 6 && p.kbs() == 1, "valid small plan");
    }

    // Invalid dims & KS divisibility
    { auto s = base(); s.Nq = 0; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Nq=0"); }
    { auto s = base(); s.Nq = 24; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Nq%16!=0"); }
    { auto s = base(); s.Nk = 0; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Nk=0"); }
    { auto s = base(); s.Nk = 18; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Nk%16!=0"); }
    { auto s = base(); s.Nv = -16; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Nv<0"); }
    { auto s = base(); s.Nv = 30; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Nv%16!=0"); }
    { auto s = base(); s.K = 0; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "K=0"); }
    { auto s = base(); s.K = 240; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "K%32!=0"); }
    { auto s = base(); s.K = 128; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "(K/32)%8!=0"); }

    // Grid overflow (> INT_MAX work-items)
    { auto s = base(); s.Nq = 1 << 28; s.Nk = 1 << 28; s.Nv = 1 << 28;
      must_throw([&] { (void)qkv::QkvPlan::make(s); }, "grid total_wi overflow INT_MAX"); }

    // Null pointers
    { auto s = base(); s.Wq = nullptr; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Wq null"); }
    { auto s = base(); s.Wk = nullptr; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Wk null"); }
    { auto s = base(); s.Wv = nullptr; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Wv null"); }
    { auto s = base(); s.X = nullptr; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "X null"); }
    { auto s = base(); s.Yq = nullptr; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Yq null"); }
    { auto s = base(); s.Yk = nullptr; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Yk null"); }
    { auto s = base(); s.Yv = nullptr; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Yv null"); }

    // Alignment
    { auto s = base(); s.Wq = pwq + 16; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Wq misaligned 32B"); }
    { auto s = base(); s.Wk = pwk + 8; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Wk misaligned 32B"); }
    { auto s = base(); s.Wv = pwv + 4; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Wv misaligned 32B"); }
    { auto s = base(); s.X = px + 4; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "X misaligned 16B"); }
    { auto s = base(); s.Yq = reinterpret_cast<float *>(reinterpret_cast<uint8_t *>(pyq) + 2);
      must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Yq misaligned 4B"); }

    // Short capacities
    { auto s = base(); s.wq_bytes -= 1; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "wq_bytes short"); }
    { auto s = base(); s.wk_bytes -= 1; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "wk_bytes short"); }
    { auto s = base(); s.wv_bytes -= 1; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "wv_bytes short"); }
    { auto s = base(); s.x_elems -= 1; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "x_elems short"); }
    { auto s = base(); s.yq_elems -= 1; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "yq_elems short"); }
    { auto s = base(); s.yk_elems -= 1; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "yk_elems short"); }
    { auto s = base(); s.yv_elems -= 1; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "yv_elems short"); }

    // Capacity byte overflow & 64-bit address wrap
    { auto s = base(); s.x_elems = std::numeric_limits<size_t>::max() / sizeof(uint16_t) + 1u;
      must_throw([&] { (void)qkv::QkvPlan::make(s); }, "x_elems byte overflow"); }
    { auto s = base(); s.yq_elems = std::numeric_limits<size_t>::max() / sizeof(float) + 1u;
      must_throw([&] { (void)qkv::QkvPlan::make(s); }, "yq_elems byte overflow"); }
    { auto s = base(); s.Wq = reinterpret_cast<const uint8_t *>(static_cast<uintptr_t>(0) - 4096u);
      s.wq_bytes = 65536u; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Wq address wrap"); }
    { auto s = base(); s.Yq = reinterpret_cast<float *>(static_cast<uintptr_t>(0) - 512u);
      s.yq_elems = 512u; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Yq address wrap"); }

    // Pairwise output overlaps & output-vs-input overlaps
    { auto s = base(); s.Yk = s.Yq; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Yq overlaps Yk"); }
    { auto s = base(); s.Yv = s.Yq + 1; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Yq overlaps Yv"); }
    { auto s = base(); s.Yv = s.Yk; must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Yk overlaps Yv"); }
    { auto s = base(); s.Yq = reinterpret_cast<float *>(const_cast<uint16_t *>(s.X));
      must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Yq overlaps X"); }
    { auto s = base(); s.Yk = reinterpret_cast<float *>(const_cast<uint8_t *>(s.Wk));
      must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Yk overlaps Wk"); }
    { auto s = base(); s.Yv = reinterpret_cast<float *>(const_cast<uint8_t *>(s.Wv));
      must_throw([&] { (void)qkv::QkvPlan::make(s); }, "Yv overlaps Wv"); }
}

bool verify_output(const char *case_name, const char *tag,
                   const std::vector<float> &hr, const std::vector<float> &hc,
                   const std::vector<float> &hcpu, size_t elems,
                   bool require_cpu_0ulp, double cpu_tol) {
    // Leading & trailing guard rings on BOTH ref and cand
    for (size_t g = 0; g < GUARD_EL; ++g) {
        const size_t tail = GUARD_EL + elems + g;
        if (fbits(hr[g]) != POISON_A || fbits(hr[tail]) != POISON_A) {
            std::fprintf(stderr, "GUARD_FAIL %s %s ref g=%zu got=0x%08x/0x%08x\n",
                         case_name, tag, g, fbits(hr[g]), fbits(hr[tail]));
            return false;
        }
        if (fbits(hc[g]) != POISON_B || fbits(hc[tail]) != POISON_B) {
            std::fprintf(stderr, "GUARD_FAIL %s %s cand g=%zu got=0x%08x/0x%08x\n",
                         case_name, tag, g, fbits(hc[g]), fbits(hc[tail]));
            return false;
        }
    }

    size_t gpu_diff = 0;
    size_t cpu_diff_ulp = 0;
    double max_cpu_err = 0.0;
    for (size_t i = 0; i < elems; ++i) {
        const float vr = hr[GUARD_EL + i];
        const float vc = hc[GUARD_EL + i];
        const float vcpu = hcpu[i];
        const uint32_t br = fbits(vr), bc = fbits(vc), bcpu = fbits(vcpu);
        if (br != bc) {
            if (gpu_diff < 5u) {
                std::fprintf(stderr, "GPU_DIFF %s %s idx=%zu ref=%.8g(0x%08x) cand=%.8g(0x%08x)\n",
                             case_name, tag, i, vr, br, vc, bc);
            }
            ++gpu_diff;
        }
        if (require_cpu_0ulp) {
            if (bc != bcpu) {
                if (cpu_diff_ulp < 5u) {
                    std::fprintf(stderr, "CPU_0ULP_DIFF %s %s idx=%zu cpu=%.8g(0x%08x) gpu=%.8g(0x%08x)\n",
                                 case_name, tag, i, vcpu, bcpu, vc, bc);
                }
                ++cpu_diff_ulp;
            }
        } else {
            if (!std::isfinite(vc) || !std::isfinite(vcpu)) {
                std::fprintf(stderr, "NONFINITE %s %s idx=%zu cpu=%.8g gpu=%.8g\n", case_name, tag, i, vcpu, vc);
                return false;
            }
            const double abs_e = std::fabs(static_cast<double>(vc) - static_cast<double>(vcpu));
            const double scale = std::max(1.0, std::fabs(static_cast<double>(vcpu)));
            const double rel_e = abs_e / scale;
            if (rel_e > max_cpu_err) max_cpu_err = rel_e;
        }
    }
    if (gpu_diff > 0u) return false;
    if (require_cpu_0ulp && cpu_diff_ulp > 0u) return false;
    if (!require_cpu_0ulp && max_cpu_err > cpu_tol) {
        std::fprintf(stderr, "CPU_TOL_FAIL %s %s max_rel_err=%.3e > tol=%.3e\n", case_name, tag, max_cpu_err, cpu_tol);
        return false;
    }
    return true;
}

bool run_case(Device &d, bool *skip_free, const char *name,
              int Nq, int Nk, int Nv, int K, Pattern pat, uint64_t seed,
              bool require_cpu_0ulp, double cpu_tol) {
    check_not_poisoned(skip_free);
    const size_t x_el = static_cast<size_t>(qkv::SLOTS) * K;
    const size_t yq_el = static_cast<size_t>(qkv::SLOTS) * Nq;
    const size_t yk_el = static_cast<size_t>(qkv::SLOTS) * Nk;
    const size_t yv_el = static_cast<size_t>(qkv::SLOTS) * Nv;
    const size_t yq_tot = GUARD_EL + yq_el + GUARD_EL;
    const size_t yk_tot = GUARD_EL + yk_el + GUARD_EL;
    const size_t yv_tot = GUARD_EL + yv_el + GUARD_EL;

    // Host transfer buffers declared BEFORE DevBufs & QueueDrainGuard!
    std::vector<uint8_t> hwq = make_repacked_w(Nq, K, pat, seed + 11u);
    std::vector<uint8_t> hwk = make_repacked_w(Nk, K, pat, seed + 23u);
    std::vector<uint8_t> hwv = make_repacked_w(Nv, K, pat, seed + 37u);
    std::vector<uint16_t> hx = make_x_f16(K, pat, seed + 53u);

    std::vector<float> hyq_cpu(yq_el), hyk_cpu(yk_el), hyv_cpu(yv_el);
    std::vector<float> hyq_ref(yq_tot), hyk_ref(yk_tot), hyv_ref(yv_tot);
    std::vector<float> hyq_cand(yq_tot), hyk_cand(yk_tot), hyv_cand(yv_tot);

    // Independent CPU reference via QkvPlan + host_ref::eval (aligned copies via aligned_alloc or host vector check)
    {
        auto alloc_aligned = [](size_t align, size_t bytes) -> void * {
            const size_t sz = ((std::max<size_t>(1u, bytes) + align - 1u) / align) * align;
            void *p = std::aligned_alloc(align, sz);
            if (!p) throw std::bad_alloc();
            return p;
        };
        struct FreeDeleter { void operator()(void *p) const noexcept { std::free(p); } };
        std::unique_ptr<uint8_t, FreeDeleter> awq(static_cast<uint8_t *>(alloc_aligned(64u, hwq.size())));
        std::unique_ptr<uint8_t, FreeDeleter> awk(static_cast<uint8_t *>(alloc_aligned(64u, hwk.size())));
        std::unique_ptr<uint8_t, FreeDeleter> awv(static_cast<uint8_t *>(alloc_aligned(64u, hwv.size())));
        std::unique_ptr<uint16_t, FreeDeleter> ax(static_cast<uint16_t *>(alloc_aligned(64u, hx.size() * sizeof(uint16_t))));
        std::memcpy(awq.get(), hwq.data(), hwq.size());
        std::memcpy(awk.get(), hwk.data(), hwk.size());
        std::memcpy(awv.get(), hwv.data(), hwv.size());
        std::memcpy(ax.get(), hx.data(), hx.size() * sizeof(uint16_t));

        qkv::QkvSpec hsp{};
        hsp.Nq = Nq; hsp.Nk = Nk; hsp.Nv = Nv; hsp.K = K;
        hsp.Wq = awq.get(); hsp.wq_bytes = hwq.size();
        hsp.Wk = awk.get(); hsp.wk_bytes = hwk.size();
        hsp.Wv = awv.get(); hsp.wv_bytes = hwv.size();
        hsp.X = ax.get(); hsp.x_elems = x_el;
        hsp.Yq = hyq_cpu.data(); hsp.yq_elems = yq_el;
        hsp.Yk = hyk_cpu.data(); hsp.yk_elems = yk_el;
        hsp.Yv = hyv_cpu.data(); hsp.yv_elems = yv_el;
        const qkv::QkvPlan hp = qkv::QkvPlan::make(hsp);
        qkv::host_ref::eval(hp);
    }

    DevBuf<uint8_t> dwq(d.q, hwq.size(), skip_free);
    DevBuf<uint8_t> dwk(d.q, hwk.size(), skip_free);
    DevBuf<uint8_t> dwv(d.q, hwv.size(), skip_free);
    DevBuf<uint16_t> dx(d.q, x_el, skip_free);
    DevBuf<float> dyq_ref(d.q, yq_tot, skip_free);
    DevBuf<float> dyk_ref(d.q, yk_tot, skip_free);
    DevBuf<float> dyv_ref(d.q, yv_tot, skip_free);
    DevBuf<float> dyq_cand(d.q, yq_tot, skip_free);
    DevBuf<float> dyk_cand(d.q, yk_tot, skip_free);
    DevBuf<float> dyv_cand(d.q, yv_tot, skip_free);
    QueueDrainGuard qg{d.q, skip_free};

    upload_sync(d.q, dwq.data(), hwq.data(), hwq.size(), skip_free);
    upload_sync(d.q, dwk.data(), hwk.data(), hwk.size(), skip_free);
    upload_sync(d.q, dwv.data(), hwv.data(), hwv.size(), skip_free);
    upload_sync(d.q, dx.data(), hx.data(), x_el, skip_free);

    fill_dev_u32_f32(d.q, dyq_ref.data(), yq_tot, POISON_A, skip_free);
    fill_dev_u32_f32(d.q, dyk_ref.data(), yk_tot, POISON_A, skip_free);
    fill_dev_u32_f32(d.q, dyv_ref.data(), yv_tot, POISON_A, skip_free);
    fill_dev_u32_f32(d.q, dyq_cand.data(), yq_tot, POISON_B, skip_free);
    fill_dev_u32_f32(d.q, dyk_cand.data(), yk_tot, POISON_B, skip_free);
    fill_dev_u32_f32(d.q, dyv_cand.data(), yv_tot, POISON_B, skip_free);

    // Incumbent: 3 separate dspreg::launch_ks<8>
    const dspreg::Plan pq = dspreg::Plan::make(dspreg::PlanInput{
        Nq, K, 8, dwq.data(), hwq.size(), dx.data(), x_el, dyq_ref.data() + GUARD_EL, yq_el});
    const dspreg::Plan pk = dspreg::Plan::make(dspreg::PlanInput{
        Nk, K, 8, dwk.data(), hwk.size(), dx.data(), x_el, dyk_ref.data() + GUARD_EL, yk_el});
    const dspreg::Plan pv = dspreg::Plan::make(dspreg::PlanInput{
        Nv, K, 8, dwv.data(), hwv.size(), dx.data(), x_el, dyv_ref.data() + GUARD_EL, yv_el});
    wait_event_checked(dspreg::launch_ks<8>(d.q, pq), skip_free);
    wait_event_checked(dspreg::launch_ks<8>(d.q, pk), skip_free);
    wait_event_checked(dspreg::launch_ks<8>(d.q, pv), skip_free);

    // Candidate: 1 fused df2qkv::launch
    qkv::QkvSpec dsp{};
    dsp.Nq = Nq; dsp.Nk = Nk; dsp.Nv = Nv; dsp.K = K;
    dsp.Wq = dwq.data(); dsp.wq_bytes = hwq.size();
    dsp.Wk = dwk.data(); dsp.wk_bytes = hwk.size();
    dsp.Wv = dwv.data(); dsp.wv_bytes = hwv.size();
    dsp.X = dx.data(); dsp.x_elems = x_el;
    dsp.Yq = dyq_cand.data() + GUARD_EL; dsp.yq_elems = yq_el;
    dsp.Yk = dyk_cand.data() + GUARD_EL; dsp.yk_elems = yk_el;
    dsp.Yv = dyv_cand.data() + GUARD_EL; dsp.yv_elems = yv_el;
    const qkv::QkvPlan dp = qkv::QkvPlan::make(dsp);
    wait_event_checked(qkv::launch(d.q, dp), skip_free);

    download_sync(d.q, hyq_ref.data(), dyq_ref.data(), yq_tot, skip_free);
    download_sync(d.q, hyk_ref.data(), dyk_ref.data(), yk_tot, skip_free);
    download_sync(d.q, hyv_ref.data(), dyv_ref.data(), yv_tot, skip_free);
    download_sync(d.q, hyq_cand.data(), dyq_cand.data(), yq_tot, skip_free);
    download_sync(d.q, hyk_cand.data(), dyk_cand.data(), yk_tot, skip_free);
    download_sync(d.q, hyv_cand.data(), dyv_cand.data(), yv_tot, skip_free);

    const bool ok_q = verify_output(name, "Yq", hyq_ref, hyq_cand, hyq_cpu, yq_el, require_cpu_0ulp, cpu_tol);
    const bool ok_k = verify_output(name, "Yk", hyk_ref, hyk_cand, hyk_cpu, yk_el, require_cpu_0ulp, cpu_tol);
    const bool ok_v = verify_output(name, "Yv", hyv_ref, hyv_cand, hyv_cpu, yv_el, require_cpu_0ulp, cpu_tol);
    if (!ok_q || !ok_k || !ok_v) return false;

    uint64_t h = fnv1a_u64(hyq_cand.data() + GUARD_EL, yq_el * sizeof(float));
    h = fnv1a_u64(hyk_cand.data() + GUARD_EL, yk_el * sizeof(float), h);
    h = fnv1a_u64(hyv_cand.data() + GUARD_EL, yv_el * sizeof(float), h);
    std::printf("[PASS] %-28s N=(%4d,%4d,%4d) K=%4d  0-ULP GPU-vs-GPU%s  hash=%016llx\n",
                name, Nq, Nk, Nv, K,
                require_cpu_0ulp ? "+CPU" : "+CPU(tol)",
                static_cast<unsigned long long>(h));
    return true;
}

} // namespace

int main() {
    bool skip_free = false;
    int rc = 1;
    try {
        Device d(0);
        std::printf("=== test_df2_qkv_fuse (#58B) on %s ===\n", d.name().c_str());

        // Stage 0: Fail-hard 0 B private & 0 B spill gate
        const auto inc_res = query_kernel_spill<dspreg::DspFfnRegK<8>>(d, "incumbent DspFfnRegK<8>");
        (void)inc_res;
        const auto cand_res = query_kernel_spill<qkv::DspFfnQkvRegK<8>>(d, "candidate DspFfnQkvRegK<8>");
        if (!cand_res.has_value() || cand_res->first != 0u || cand_res->second != 0u) {
            std::fprintf(stderr, "RESOURCE_GATE_FAIL: DspFfnQkvRegK<8> requires 0 B private and 0 B spill\n");
            return 1;
        }

        // Stage 1: Fail-closed QkvPlan::make validation
        int plan_checks = 0, plan_fails = 0;
        test_plan_validation(plan_checks, plan_fails);
        std::printf("[plan] %d/%d checks passed\n", plan_checks - plan_fails, plan_checks);
        if (plan_fails > 0) return 1;

        // Stage 2: Fail-closed live Sysman free VRAM preflight
        const size_t max_w = dspreg::repack_q8_bytes(qkv::DF2_NQ, qkv::DF2_K) +
                             dspreg::repack_q8_bytes(qkv::DF2_NK, qkv::DF2_K) +
                             dspreg::repack_q8_bytes(qkv::DF2_NV, qkv::DF2_K);
        const size_t max_io = static_cast<size_t>(qkv::SLOTS) * qkv::DF2_K * sizeof(uint16_t) +
                              2u * (static_cast<size_t>(qkv::SLOTS) * (qkv::DF2_NQ + qkv::DF2_NK + qkv::DF2_NV) +
                                    6u * GUARD_EL) * sizeof(float);
        const size_t need_bytes = max_w + max_io + (256ull << 20);
        size_t free_bytes = 0;
        if (!d.free_mem_opt(free_bytes) || free_bytes < need_bytes) {
            std::fprintf(stderr, "VRAM_PREFLIGHT_FAIL: free=%.1f MiB need=%.1f MiB\n",
                         static_cast<double>(free_bytes) / (1024.0 * 1024.0),
                         static_cast<double>(need_bytes) / (1024.0 * 1024.0));
            return 1;
        }
        std::printf("[vram] live Sysman free=%.1f MiB >= need=%.1f MiB OK\n",
                    static_cast<double>(free_bytes) / (1024.0 * 1024.0),
                    static_cast<double>(need_bytes) / (1024.0 * 1024.0));

        // Stage 3: GPU-vs-GPU 0-ULP + CPU reference suite inside explicit cleanup scope
        {
            int passed = 0, total = 0;
            auto run = [&](const char *name, int Nq, int Nk, int Nv, int K, Pattern pat, uint64_t seed,
                           bool cpu_0ulp, double cpu_tol) {
                ++total;
                if (run_case(d, &skip_free, name, Nq, Nk, Nv, K, pat, seed, cpu_0ulp, cpu_tol)) ++passed;
            };

            run("prod_4096_1024_1024_K2304", qkv::DF2_NQ, qkv::DF2_NK, qkv::DF2_NV, qkv::DF2_K,
                Pattern::Random, 0x58B001ull, false, 1e-3);
            run("edge_16_16_16_K256", 16, 16, 16, 256,
                Pattern::Random, 0x58B002ull, false, 1e-3);
            run("edge_48_32_64_K512", 48, 32, 64, 512,
                Pattern::Random, 0x58B003ull, false, 1e-3);
            run("exact_int_64_32_48_K256", 64, 32, 48, 256,
                Pattern::ExactInt, 0x58B004ull, true, 0.0);
            run("signed_zero_64_32_48_K256", 64, 32, 48, 256,
                Pattern::SignedZero, 0x58B005ull, true, 0.0);
            run("subnormal_64_32_48_K256", 64, 32, 48, 256,
                Pattern::Subnormal, 0x58B006ull, false, 1e-3);
            run("large_finite_64_32_48_K256", 64, 32, 48, 256,
                Pattern::LargeFinite, 0x58B007ull, true, 0.0);

            std::printf("=== SUMMARY: %d/%d GPU+CPU cases PASS (plan %d/%d) ===\n",
                        passed, total, plan_checks - plan_fails, plan_checks);
            if (passed == total && plan_fails == 0) rc = 0;
        }
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        rc = 1;
    }
    if (skip_free) {
        std::fprintf(stderr, "FATAL: queue drain failed; non-zero exit\n");
        return 1;
    }
    return rc;
}
