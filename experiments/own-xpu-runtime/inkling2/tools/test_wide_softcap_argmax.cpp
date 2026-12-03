// test_wide_softcap_argmax.cpp: Tier-1 Card-0 0-ULP bit-exactness + adversarial parity + fail-hard
// resource gate for Mega-Win #59E (src/wide_softcap_argmax.hpp — Fused Softcap + Greedy Argmax).
//
// Syntax check (FMA and -DINK_NO_FMA):
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 tools/test_wide_softcap_argmax.cpp
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 -DINK_NO_FMA tools/test_wide_softcap_argmax.cpp
//
// Usage (after AOT build):
//   ZES_ENABLE_SYSMAN=1 test_wide_softcap_argmax [card=0]
//
// Hardware safety: Card 0 only, ZERO P2P, ZERO pinned/USM-host/shared memory, fail-closed live Sysman VRAM
// preflight (+256 MiB margin), direct sycl::aligned_alloc_device/free destroyed in inner scope BEFORE exit
// status check, shared skip_free wait_checked, distinct finite poisons on physical prefix/suffix guards.

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "../src/device.hpp"
#include "../src/ops.hpp"
#include "../src/wide_softcap_argmax.hpp"

using namespace ink;

namespace {

constexpr int PROD_VOCAB = 201024;
constexpr int MAX_LD_TEST = 201216;
constexpr int MAX_ROWS_TEST = 32;
constexpr size_t GUARD = 64u;
constexpr size_t UPLOAD_CHUNK = 32u * 1024u * 1024u;
constexpr size_t VRAM_MARGIN_BYTES = 256u * 1024u * 1024u;

// Distinct finite non-NaN sentinels
constexpr uint32_t POISON_F32_INC = 0x41234567u;
constexpr uint32_t POISON_F32_CAND = 0x41765432u;
constexpr int32_t POISON_I32_INC = 0x13572468;
constexpr int32_t POISON_I32_CAND = 0x24681357;

inline uint32_t f_u32(float v) noexcept { return std::bit_cast<uint32_t>(v); }
inline float u32_f(uint32_t u) noexcept { return std::bit_cast<float>(u); }

void wait_checked(sycl::queue &q, bool *skip_free) {
    try {
        q.wait_and_throw();
    } catch (...) {
        if (skip_free) *skip_free = true;
        throw;
    }
}

struct QueueDrainGuard {
    sycl::queue &q;
    bool *skip_free = nullptr;
    ~QueueDrainGuard() noexcept {
        try {
            wait_checked(q, skip_free);
        } catch (...) {
        }
    }
};

template <class T>
struct DevBuf {
    sycl::queue *q = nullptr;
    T *ptr = nullptr;
    size_t count = 0;
    bool *skip_free = nullptr;

    DevBuf() = default;
    DevBuf(sycl::queue &qq, size_t n, bool *sf) : q(&qq), count(n), skip_free(sf) {
        if (n > 0) {
            if (n > SIZE_MAX / sizeof(T)) throw std::overflow_error("DevBuf: byte size overflow");
            ptr = static_cast<T *>(sycl::aligned_alloc_device(64u, n * sizeof(T), qq));
            if (!ptr) throw std::bad_alloc();
        }
    }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf &) = delete;
    DevBuf &operator=(const DevBuf &) = delete;
    DevBuf(DevBuf &&o) noexcept : q(o.q), ptr(o.ptr), count(o.count), skip_free(o.skip_free) {
        o.q = nullptr;
        o.ptr = nullptr;
        o.count = 0;
        o.skip_free = nullptr;
    }
    DevBuf &operator=(DevBuf &&o) noexcept {
        if (this != &o) {
            reset();
            q = o.q;
            ptr = o.ptr;
            count = o.count;
            skip_free = o.skip_free;
            o.q = nullptr;
            o.ptr = nullptr;
            o.count = 0;
            o.skip_free = nullptr;
        }
        return *this;
    }
    void reset() noexcept {
        if (q && ptr) {
            bool can_free = !(skip_free && *skip_free);
            if (can_free) {
                try {
                    wait_checked(*q, skip_free);
                } catch (...) {
                    can_free = false;
                }
            }
            if (can_free) {
                try {
                    sycl::free(ptr, *q);
                } catch (...) {
                }
            }
        }
        q = nullptr;
        ptr = nullptr;
        count = 0;
        skip_free = nullptr;
    }
    T *data() noexcept { return ptr; }
    const T *data() const noexcept { return ptr; }
    size_t size() const noexcept { return count; }
};

int parse_strict_int(const char *what, const char *s, int lo, int hi) {
    if (!s || !*s) throw std::invalid_argument(std::string(what) + ": empty integer");
    for (const char *p = s; *p; ++p) {
        if (*p < '0' || *p > '9') {
            throw std::invalid_argument(std::string(what) + "='" + s + "': expected unsigned decimal digits");
        }
    }
    errno = 0;
    char *end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (errno != 0 || end == s || *end != '\0' || v < lo || v > hi) {
        throw std::invalid_argument(std::string(what) + "='" + s + "': out of range");
    }
    return static_cast<int>(v);
}

template <class T>
void upload_chunked(sycl::queue &q, T *dst, const T *src, size_t count, bool *skip_free) {
    if (count == 0) return;
    QueueDrainGuard drain{q, skip_free};
    const auto *sb = reinterpret_cast<const uint8_t *>(src);
    auto *db = reinterpret_cast<uint8_t *>(dst);
    const size_t total = count * sizeof(T);
    for (size_t off = 0; off < total; off += UPLOAD_CHUNK) {
        const size_t n = std::min(UPLOAD_CHUNK, total - off);
        q.memcpy(db + off, sb + off, n);
        wait_checked(q, skip_free);
    }
}

template <class T>
void download_sync(sycl::queue &q, T *dst, const T *src, size_t count, bool *skip_free) {
    if (count == 0) return;
    QueueDrainGuard drain{q, skip_free};
    q.memcpy(dst, src, count * sizeof(T));
    wait_checked(q, skip_free);
}

struct KernelRes {
    bool ok = false;
    size_t priv = 0;
    size_t spill = 0;
    size_t max_wg = 0;
};

template <class KN>
KernelRes query_kernel_res(Device &d, const char *label) {
    KernelRes res{};
    try {
        const sycl::kernel_id id = sycl::get_kernel_id<KN>();
        auto kb = sycl::get_kernel_bundle<sycl::bundle_state::executable>(d.ctx, {d.dev}, {id});
        const sycl::kernel k = kb.get_kernel(id);
        unsigned nargs = 0;
        try { nargs = k.get_info<sycl::info::kernel::num_args>(); } catch (...) {}
        res.priv = k.get_info<sycl::info::kernel_device_specific::private_mem_size>(d.dev);
        res.max_wg = k.get_info<sycl::info::kernel_device_specific::work_group_size>(d.dev);
        if (!d.dev.has(sycl::aspect::ext_intel_spill_memory_size)) {
            std::printf("R. %-36s args=%2u  private=%4zu B  spill=UNSUPPORTED  max_wg=%zu\n",
                        label, nargs, res.priv, res.max_wg);
            res.ok = false;
            return res;
        }
        res.spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("R. %-36s args=%2u  private=%4zu B  spill=%zu B  max_wg=%zu\n",
                    label, nargs, res.priv, res.spill, res.max_wg);
        res.ok = true;
        return res;
    } catch (const std::exception &e) {
        std::printf("R. %-36s query_err=%s\n", label, e.what());
        res.ok = false;
        return res;
    }
}

// Stage 1: Fail-closed Plan::make validation with mandatory expect_sub checks.
void test_plan_validation(int &pass, int &fail) {
    std::printf("\n=== Stage 1: wsam::Plan Validation (Mandatory expect_sub) ===\n");
    auto check = [&](bool cond, const char *what) {
        if (cond) ++pass;
        else {
            ++fail;
            std::fprintf(stderr, "PLAN FAIL: %s\n", what);
        }
    };
    auto expect_sub = [&](auto &&fn, const char *sub, const char *what) {
        try {
            fn();
            ++fail;
            std::fprintf(stderr, "PLAN FAIL (%s): expected exception containing '%s'\n", what, sub);
        } catch (const std::invalid_argument &e) {
            if (std::strstr(e.what(), sub) != nullptr) {
                ++pass;
            } else {
                ++fail;
                std::fprintf(stderr, "PLAN FAIL (%s): got '%s', expected '%s'\n", what, e.what(), sub);
            }
        }
    };

    std::vector<float> lg(4u * 128u), pv(4u * wsam::ARGMAX_G), ov(4u);
    std::vector<int32_t> ids(4u), pi(4u * wsam::ARGMAX_G);

    wsam::Spec sp{};
    sp.logits = lg.data();
    sp.out_ids = ids.data();
    sp.pv = pv.data();
    sp.pi = pi.data();
    sp.out_val = ov.data();
    sp.vocab = 100;
    sp.ld = 128;
    sp.nrows = 4;
    sp.cap = 30.0f;
    sp.logits_floats = lg.size();
    sp.out_ids_elems = ids.size();
    sp.pv_floats = pv.size();
    sp.pi_elems = pi.size();
    sp.out_val_floats = ov.size();

    {
        const auto p = wsam::Plan::make(sp);
        check(p.valid() && p.vocab() == 100 && p.ld() == 128 && p.nrows() == 4, "Plan valid with out_val");
        auto sp_no_ov = sp;
        sp_no_ov.out_val = nullptr;
        sp_no_ov.out_val_floats = 0;
        const auto p2 = wsam::Plan::make(sp_no_ov);
        check(p2.valid() && p2.out_val() == nullptr, "Plan valid without out_val");
    }

    expect_sub([&] { auto b = sp; b.vocab = 0; (void)wsam::Plan::make(b); }, "vocab must be in [1, 2^24]", "vocab=0");
    expect_sub([&] { auto b = sp; b.vocab = wsam::MAX_VOCAB + 1; (void)wsam::Plan::make(b); },
               "vocab must be in [1, 2^24]", "vocab>MAX");
    expect_sub([&] { auto b = sp; b.ld = 99; (void)wsam::Plan::make(b); }, "ld must be in [vocab, 2^24]", "ld < vocab");
    expect_sub([&] { auto b = sp; b.ld = wsam::MAX_VOCAB + 1; (void)wsam::Plan::make(b); },
               "ld must be in [vocab, 2^24]", "ld>MAX");
    expect_sub([&] { auto b = sp; b.nrows = 0; (void)wsam::Plan::make(b); }, "nrows must be in [1, 256]", "nrows=0");
    expect_sub([&] { auto b = sp; b.nrows = 257; (void)wsam::Plan::make(b); }, "nrows must be in [1, 256]", "nrows=257");
    expect_sub([&] { auto b = sp; b.cap = 0.0f; (void)wsam::Plan::make(b); },
               "cap must be finite, > 0, with finite reciprocal", "cap=0");
    expect_sub([&] { auto b = sp; b.cap = -30.0f; (void)wsam::Plan::make(b); },
               "cap must be finite, > 0, with finite reciprocal", "neg cap");
    expect_sub([&] { auto b = sp; b.cap = 1.0e-40f; (void)wsam::Plan::make(b); },
               "cap must be finite, > 0, with finite reciprocal", "tiny subnormal cap");
    expect_sub([&] { auto b = sp; b.cap = std::numeric_limits<float>::quiet_NaN(); (void)wsam::Plan::make(b); },
               "cap must be finite, > 0, with finite reciprocal", "NaN cap");
    expect_sub([&] { auto b = sp; b.logits = nullptr; (void)wsam::Plan::make(b); }, "null logits", "null logits");
    expect_sub([&] { auto b = sp; b.out_ids = nullptr; (void)wsam::Plan::make(b); }, "null out_ids", "null out_ids");
    expect_sub([&] { auto b = sp; b.pv = nullptr; (void)wsam::Plan::make(b); }, "null pv", "null pv");
    expect_sub([&] { auto b = sp; b.pi = nullptr; (void)wsam::Plan::make(b); }, "null pi", "null pi");
    expect_sub([&] { auto b = sp; b.logits_floats -= 1u; (void)wsam::Plan::make(b); },
               "logits capacity < nrows * ld floats", "short logits");
    expect_sub([&] { auto b = sp; b.out_ids_elems -= 1u; (void)wsam::Plan::make(b); },
               "out_ids capacity < nrows elements", "short ids");
    expect_sub([&] { auto b = sp; b.pv_floats -= 1u; (void)wsam::Plan::make(b); },
               "pv capacity < nrows * ARGMAX_G floats", "short pv");
    expect_sub([&] { auto b = sp; b.pi_elems -= 1u; (void)wsam::Plan::make(b); },
               "pi capacity < nrows * ARGMAX_G elements", "short pi");
    expect_sub([&] { auto b = sp; b.out_val_floats -= 1u; (void)wsam::Plan::make(b); },
               "out_val capacity < nrows floats", "short out_val");
    expect_sub([&] {
        auto b = sp;
        b.logits = reinterpret_cast<float *>(reinterpret_cast<uintptr_t>(lg.data()) + 2u);
        (void)wsam::Plan::make(b);
    }, "logits misaligned", "misaligned logits");
    expect_sub([&] {
        auto b = sp;
        b.logits = reinterpret_cast<float *>(~uintptr_t(15u));
        (void)wsam::Plan::make(b);
    }, "logits address range overflows", "logits wrap");
    expect_sub([&] { auto b = sp; b.pv = lg.data(); (void)wsam::Plan::make(b); }, "logits overlaps pv", "logits/pv overlap");
    expect_sub([&] { auto b = sp; b.out_val = pv.data(); (void)wsam::Plan::make(b); }, "out_val overlaps pv", "ov/pv overlap");
    std::printf("Stage 1 summary: %d PASS, %d FAIL\n", pass, fail);
}

// Fill adversarial rows covering EVERY parity trap in softcap + argmax:
//   Row 0: Distinct raw logits (1000.0f at col A, 1001.0f at col B) that both round to exact cap=30.0f -> MUST pick A!
//   Row 1: Exact ties at WG boundaries (col=0, col=span-1, col=span, col=vocab-1) -> MUST pick col=0!
//   Row 2: Winner strictly at last valid col (vocab - 1), while padding [vocab, ld) has +Inf & 1e30f!
//   Row 3: NaNs (+NaN at col 5, -NaN at col 17, finite max at col 4000) -> matches incumbent NaN handling!
//   Row 4: ALL NaNs across entire row -> matches incumbent all-NaN handling!
//   Row 5: All -Inf & -1e30f with tie on -cap -> matches incumbent tie rule!
//   Row 6: Signed zeros (-0.0f vs +0.0f) and subnormals as the maximum!
//   Row 7: +Inf tie across two WGs (WG 10 lane 0 & WG 50 lane 15) + padding +Inf!
void inject_adversarial_rows(std::vector<float> &lg, int nrows, int vocab, int ld, uint64_t seed) {
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> nd(0.0f, 8.0f);
    for (int r = 0; r < nrows; ++r) {
        float *row = lg.data() + static_cast<size_t>(r) * static_cast<size_t>(ld);
        for (int c = 0; c < vocab; ++c) row[c] = nd(rng);
        // Put huge values in padding [vocab, ld) on EVERY row to catch any out-of-bounds argmax read!
        for (int c = vocab; c < ld; ++c) {
            row[c] = ((c & 1) == 0) ? std::numeric_limits<float>::infinity() : 1.0e30f;
        }
    }
    const int span = wsam::pass1_span(vocab);
    auto row_at = [&](int r) -> float * { return lg.data() + static_cast<size_t>(r) * static_cast<size_t>(ld); };

    // Row 0: saturated softcap tie (1000.0f vs 1001.0f -> both tanh(...) * cap == cap; first index must win!)
    if (nrows >= 1) {
        float *r0 = row_at(0);
        for (int c = 0; c < vocab; ++c) r0[c] = -5.0f;
        const int idx_a = std::min(vocab - 1, span * 3 + 17);
        const int idx_b = std::min(vocab - 1, span * 41 + 255);
        r0[idx_a] = 1000.0f;
        r0[idx_b] = 1001.0f; // larger RAW value, IDENTICAL rounded capped value!
    }
    // Row 1: exact ties at col=0, WG boundary span-1, span, and vocab-1
    if (nrows >= 2) {
        float *r1 = row_at(1);
        for (int c = 0; c < vocab; ++c) r1[c] = -10.0f;
        r1[0] = 12.5f;
        if (span > 1 && span - 1 < vocab) r1[span - 1] = 12.5f;
        if (span < vocab) r1[span] = 12.5f;
        r1[vocab - 1] = 12.5f;
    }
    // Row 2: unique max at col = vocab - 1 with +Inf in padding
    if (nrows >= 3) {
        float *r2 = row_at(2);
        for (int c = 0; c < vocab; ++c) r2[c] = -1.0f;
        r2[vocab - 1] = 7.25f;
    }
    // Row 3: NaN before and after finite max
    if (nrows >= 4) {
        float *r3 = row_at(3);
        r3[5] = u32_f(0x7fc01234u);
        r3[17] = u32_f(0xffc05678u);
        if (4000 < vocab) r3[4000] = 25.0f;
        if (5000 < vocab) r3[5000] = u32_f(0x7fc09abcu);
    }
    // Row 4: all-NaN row
    if (nrows >= 5) {
        float *r4 = row_at(4);
        for (int c = 0; c < vocab; ++c) r4[c] = u32_f(0x7fc00001u + static_cast<uint32_t>(c & 0xff));
    }
    // Row 5: all -Inf & very negative values
    if (nrows >= 6) {
        float *r5 = row_at(5);
        for (int c = 0; c < vocab; ++c) r5[c] = -std::numeric_limits<float>::infinity();
        if (span * 7 + 3 < vocab) r5[span * 7 + 3] = -1.0e30f;
    }
    // Row 6: signed zeros & subnormals as max
    if (nrows >= 7) {
        float *r6 = row_at(6);
        for (int c = 0; c < vocab; ++c) r6[c] = -2.0f;
        const int ia = std::min(vocab - 1, span * 2 + 4);
        const int ib = std::min(vocab - 1, span * 5 + 9);
        r6[ia] = -0.0f;
        r6[ib] = +0.0f;
        if (span * 6 < vocab) r6[span * 6] = -1.0e-40f;
    }
    // Row 7: +Inf tie across two WGs
    if (nrows >= 8) {
        float *r7 = row_at(7);
        const int ia = std::min(vocab - 1, span * 10);
        const int ib = std::min(vocab - 1, span * 50 + 15);
        r7[ia] = std::numeric_limits<float>::infinity();
        r7[ib] = std::numeric_limits<float>::infinity();
    }
}

} // namespace

int main(int argc, char **argv) {
#ifdef INK_NO_FMA
    const char *fma_tag = "NO_FMA";
#else
    const char *fma_tag = "FMA";
#endif
    try {
        if (argc > 2) throw std::invalid_argument("usage: test_wide_softcap_argmax [card=0]");
        const int card = (argc == 2) ? parse_strict_int("card", argv[1], 0, 7) : 0;

        int pass = 0, fail = 0;
        test_plan_validation(pass, fail);
        if (fail != 0) {
            std::printf("\ntest_wide_softcap_argmax [%s]: %d PASS, %d FAIL (aborted after Stage 1)\n", fma_tag, pass, fail);
            return 1;
        }

        Device d(card);
        bool skip_free = false;
        std::printf("\ntest_wide_softcap_argmax [%s] card=%d dev='%s'\n",
                    fma_tag, card, d.dev.get_info<sycl::info::device::name>().c_str());

        // Stage 0: Fail-hard compiled kernel resource gate
        std::printf("\n=== Stage 0: Resource Gate (0 B private / 0 B spill / max_wg >= 256) ===\n");
        const KernelRes r_p1 = query_kernel_res<wsam::SoftcapArgmaxPass1K>(d, "wsam::SoftcapArgmaxPass1K");
        const KernelRes r_p2 = query_kernel_res<wsam::SoftcapArgmaxPass2K>(d, "wsam::SoftcapArgmaxPass2K");
        if (!r_p1.ok || r_p1.priv != 0u || r_p1.spill != 0u || r_p1.max_wg < static_cast<size_t>(wsam::PASS1_WG) ||
            !r_p2.ok || r_p2.priv != 0u || r_p2.spill != 0u || r_p2.max_wg < static_cast<size_t>(wsam::PASS2_WG)) {
            std::fprintf(stderr, "ABORT: Stage 0 resource gate failed!\n");
            return 2;
        }
        ++pass;

        // Stage 2: Fail-closed live Sysman VRAM preflight
        if (!d.dev.has(sycl::aspect::ext_intel_free_memory)) {
            std::fprintf(stderr, "VRAM preflight: NOT LIVE (set ZES_ENABLE_SYSMAN=1)\n");
            throw std::runtime_error("VRAM preflight refused: NOT LIVE");
        }
        const size_t max_lg = static_cast<size_t>(MAX_ROWS_TEST) * static_cast<size_t>(MAX_LD_TEST);
        const size_t max_sc = static_cast<size_t>(MAX_ROWS_TEST) * static_cast<size_t>(wsam::ARGMAX_G);
        const size_t need = 2u * (GUARD + max_lg + GUARD) * sizeof(float) +
                            2u * (GUARD + max_sc + GUARD) * (sizeof(float) + sizeof(int32_t)) +
                            2u * (GUARD + MAX_ROWS_TEST + GUARD) * (sizeof(int32_t) + sizeof(float));
        const size_t avail = d.dev.get_info<sycl::ext::intel::info::device::free_memory>();
        std::printf("VRAM preflight (LIVE): need=%.1f MiB, free=%.1f MiB (margin=%.0f MiB)\n",
                    static_cast<double>(need) / (1024.0 * 1024.0),
                    static_cast<double>(avail) / (1024.0 * 1024.0),
                    static_cast<double>(VRAM_MARGIN_BYTES) / (1024.0 * 1024.0));
        if (avail < need + VRAM_MARGIN_BYTES) throw std::runtime_error("VRAM preflight failed");

        // Explicit inner scope: ALL DevBufs & QueueDrainGuards destroy & drain BEFORE checking skip_free!
        {
            DevBuf<float> d_lg_inc(d.q, GUARD + max_lg + GUARD, &skip_free);
            DevBuf<float> d_lg_cand(d.q, GUARD + max_lg + GUARD, &skip_free);
            DevBuf<float> d_pv_inc(d.q, GUARD + max_sc + GUARD, &skip_free);
            DevBuf<float> d_pv_cand(d.q, GUARD + max_sc + GUARD, &skip_free);
            DevBuf<int32_t> d_pi_inc(d.q, GUARD + max_sc + GUARD, &skip_free);
            DevBuf<int32_t> d_pi_cand(d.q, GUARD + max_sc + GUARD, &skip_free);
            DevBuf<int32_t> d_id_inc(d.q, GUARD + MAX_ROWS_TEST + GUARD, &skip_free);
            DevBuf<int32_t> d_id_cand(d.q, GUARD + MAX_ROWS_TEST + GUARD, &skip_free);
            DevBuf<float> d_ov_inc(d.q, GUARD + MAX_ROWS_TEST + GUARD, &skip_free);
            DevBuf<float> d_ov_cand(d.q, GUARD + MAX_ROWS_TEST + GUARD, &skip_free);

            std::vector<float> h_raw(max_lg);
            std::vector<float> h_lg_inc(GUARD + max_lg + GUARD), h_lg_cand(GUARD + max_lg + GUARD);
            std::vector<float> h_pv_inc(GUARD + max_sc + GUARD), h_pv_cand(GUARD + max_sc + GUARD);
            std::vector<int32_t> h_pi_inc(GUARD + max_sc + GUARD), h_pi_cand(GUARD + max_sc + GUARD);
            std::vector<int32_t> h_id_inc(GUARD + MAX_ROWS_TEST + GUARD), h_id_cand(GUARD + MAX_ROWS_TEST + GUARD);
            std::vector<float> h_ov_inc(GUARD + MAX_ROWS_TEST + GUARD), h_ov_cand(GUARD + MAX_ROWS_TEST + GUARD);

            struct Case {
                int nrows;
                int vocab;
                int ld;
                float cap;
                bool use_out_val;
            };
            const std::array<Case, 10> cases{{
                {1,  PROD_VOCAB, 201024, 30.0f, true},
                {4,  PROD_VOCAB, 201088, 30.0f, false},
                {8,  PROD_VOCAB, 201024, 30.0f, true},
                {8,  PROD_VOCAB, 201216, 50.0f, true},
                {9,  PROD_VOCAB, 201088, 30.0f, false},
                {16, PROD_VOCAB, 201024, 30.0f, true},
                {32, PROD_VOCAB, 201024, 30.0f, true},
                {32, PROD_VOCAB, 201088, 30.0f, false},
                {32, PROD_VOCAB, 201216, 50.0f, true},
                {8,  1000,       1280,   30.0f, true}, // short-span (span=16 < AW=256) + large padding
            }};

            std::printf("\n=== Stage 3: GPU-vs-GPU 0-ULP Bit-Exactness & Adversarial Parity Matrix ===\n");
            for (size_t ci = 0; ci < cases.size(); ++ci) {
                const Case &c = cases[ci];
                const size_t n_lg = static_cast<size_t>(c.nrows) * static_cast<size_t>(c.ld);
                const size_t n_sc = static_cast<size_t>(c.nrows) * static_cast<size_t>(wsam::ARGMAX_G);
                const size_t n_id = static_cast<size_t>(c.nrows);

                inject_adversarial_rows(h_raw, c.nrows, c.vocab, c.ld, 0x59e00000ull + ci);

                // Distinct poisons on prefix/suffix guards + output buffers
                std::fill(h_lg_inc.begin(), h_lg_inc.begin() + static_cast<ptrdiff_t>(GUARD + n_lg + GUARD), u32_f(POISON_F32_INC));
                std::fill(h_lg_cand.begin(), h_lg_cand.begin() + static_cast<ptrdiff_t>(GUARD + n_lg + GUARD), u32_f(POISON_F32_CAND));
                std::memcpy(h_lg_inc.data() + GUARD, h_raw.data(), n_lg * sizeof(float));
                std::memcpy(h_lg_cand.data() + GUARD, h_raw.data(), n_lg * sizeof(float));

                std::fill(h_pv_inc.begin(), h_pv_inc.begin() + static_cast<ptrdiff_t>(GUARD + n_sc + GUARD), u32_f(POISON_F32_INC));
                std::fill(h_pv_cand.begin(), h_pv_cand.begin() + static_cast<ptrdiff_t>(GUARD + n_sc + GUARD), u32_f(POISON_F32_CAND));
                std::fill(h_pi_inc.begin(), h_pi_inc.begin() + static_cast<ptrdiff_t>(GUARD + n_sc + GUARD), POISON_I32_INC);
                std::fill(h_pi_cand.begin(), h_pi_cand.begin() + static_cast<ptrdiff_t>(GUARD + n_sc + GUARD), POISON_I32_CAND);
                std::fill(h_id_inc.begin(), h_id_inc.begin() + static_cast<ptrdiff_t>(GUARD + n_id + GUARD), POISON_I32_INC);
                std::fill(h_id_cand.begin(), h_id_cand.begin() + static_cast<ptrdiff_t>(GUARD + n_id + GUARD), POISON_I32_CAND);
                std::fill(h_ov_inc.begin(), h_ov_inc.begin() + static_cast<ptrdiff_t>(GUARD + n_id + GUARD), u32_f(POISON_F32_INC));
                std::fill(h_ov_cand.begin(), h_ov_cand.begin() + static_cast<ptrdiff_t>(GUARD + n_id + GUARD), u32_f(POISON_F32_CAND));

                upload_chunked(d.q, d_lg_inc.data(), h_lg_inc.data(), GUARD + n_lg + GUARD, &skip_free);
                upload_chunked(d.q, d_lg_cand.data(), h_lg_cand.data(), GUARD + n_lg + GUARD, &skip_free);
                upload_chunked(d.q, d_pv_inc.data(), h_pv_inc.data(), GUARD + n_sc + GUARD, &skip_free);
                upload_chunked(d.q, d_pv_cand.data(), h_pv_cand.data(), GUARD + n_sc + GUARD, &skip_free);
                upload_chunked(d.q, d_pi_inc.data(), h_pi_inc.data(), GUARD + n_sc + GUARD, &skip_free);
                upload_chunked(d.q, d_pi_cand.data(), h_pi_cand.data(), GUARD + n_sc + GUARD, &skip_free);
                upload_chunked(d.q, d_id_inc.data(), h_id_inc.data(), GUARD + n_id + GUARD, &skip_free);
                upload_chunked(d.q, d_id_cand.data(), h_id_cand.data(), GUARD + n_id + GUARD, &skip_free);
                upload_chunked(d.q, d_ov_inc.data(), h_ov_inc.data(), GUARD + n_id + GUARD, &skip_free);
                upload_chunked(d.q, d_ov_cand.data(), h_ov_cand.data(), GUARD + n_id + GUARD, &skip_free);

                wsam::Spec sp{};
                sp.logits = d_lg_cand.data() + GUARD;
                sp.out_ids = d_id_cand.data() + GUARD;
                sp.pv = d_pv_cand.data() + GUARD;
                sp.pi = d_pi_cand.data() + GUARD;
                sp.out_val = c.use_out_val ? (d_ov_cand.data() + GUARD) : nullptr;
                sp.vocab = c.vocab;
                sp.ld = c.ld;
                sp.nrows = c.nrows;
                sp.cap = c.cap;
                sp.logits_floats = n_lg;
                sp.out_ids_elems = n_id;
                sp.pv_floats = n_sc;
                sp.pi_elems = n_sc;
                sp.out_val_floats = c.use_out_val ? n_id : 0u;

                {
                    QueueDrainGuard drain{d.q, &skip_free};
                    ops::softcap(d.q, d_lg_inc.data() + GUARD, n_lg, c.cap);
#ifndef INK_WIDE_MULTI
                    ops::argmax_rows2(d.q, d_lg_inc.data() + GUARD, static_cast<size_t>(c.ld), c.vocab, c.nrows,
                                      d_id_inc.data() + GUARD, d_pv_inc.data() + GUARD, d_pi_inc.data() + GUARD,
                                      c.use_out_val ? (d_ov_inc.data() + GUARD) : nullptr);
#else
                    ops::argmax_rows2(d.q, d_lg_inc.data() + GUARD, static_cast<size_t>(c.ld), c.vocab, c.nrows,
                                      d_id_inc.data() + GUARD, d_pv_inc.data() + GUARD, d_pi_inc.data() + GUARD);
#endif
                    wsam::launch_softcap_argmax(d.q, wsam::Plan::make(sp));
                    wait_checked(d.q, &skip_free);
                }

                download_sync(d.q, h_lg_inc.data(), d_lg_inc.data(), GUARD + n_lg + GUARD, &skip_free);
                download_sync(d.q, h_lg_cand.data(), d_lg_cand.data(), GUARD + n_lg + GUARD, &skip_free);
                download_sync(d.q, h_pv_inc.data(), d_pv_inc.data(), GUARD + n_sc + GUARD, &skip_free);
                download_sync(d.q, h_pv_cand.data(), d_pv_cand.data(), GUARD + n_sc + GUARD, &skip_free);
                download_sync(d.q, h_pi_inc.data(), d_pi_inc.data(), GUARD + n_sc + GUARD, &skip_free);
                download_sync(d.q, h_pi_cand.data(), d_pi_cand.data(), GUARD + n_sc + GUARD, &skip_free);
                download_sync(d.q, h_id_inc.data(), d_id_inc.data(), GUARD + n_id + GUARD, &skip_free);
                download_sync(d.q, h_id_cand.data(), d_id_cand.data(), GUARD + n_id + GUARD, &skip_free);
                download_sync(d.q, h_ov_inc.data(), d_ov_inc.data(), GUARD + n_id + GUARD, &skip_free);
                download_sync(d.q, h_ov_cand.data(), d_ov_cand.data(), GUARD + n_id + GUARD, &skip_free);

                bool ok = true;
                const char *why = "";

                // 1. Guards untouched on EVERY buffer
                for (size_t i = 0; i < GUARD && ok; ++i) {
                    if (f_u32(h_lg_inc[i]) != POISON_F32_INC || f_u32(h_lg_inc[GUARD + n_lg + i]) != POISON_F32_INC ||
                        f_u32(h_lg_cand[i]) != POISON_F32_CAND || f_u32(h_lg_cand[GUARD + n_lg + i]) != POISON_F32_CAND) {
                        ok = false; why = "logits guard clobbered";
                    }
                    if (f_u32(h_pv_inc[i]) != POISON_F32_INC || f_u32(h_pv_inc[GUARD + n_sc + i]) != POISON_F32_INC ||
                        f_u32(h_pv_cand[i]) != POISON_F32_CAND || f_u32(h_pv_cand[GUARD + n_sc + i]) != POISON_F32_CAND ||
                        h_pi_inc[i] != POISON_I32_INC || h_pi_inc[GUARD + n_sc + i] != POISON_I32_INC ||
                        h_pi_cand[i] != POISON_I32_CAND || h_pi_cand[GUARD + n_sc + i] != POISON_I32_CAND) {
                        ok = false; why = "pv/pi guard clobbered";
                    }
                    if (h_id_inc[i] != POISON_I32_INC || h_id_inc[GUARD + n_id + i] != POISON_I32_INC ||
                        h_id_cand[i] != POISON_I32_CAND || h_id_cand[GUARD + n_id + i] != POISON_I32_CAND ||
                        f_u32(h_ov_inc[i]) != POISON_F32_INC || f_u32(h_ov_inc[GUARD + n_id + i]) != POISON_F32_INC ||
                        f_u32(h_ov_cand[i]) != POISON_F32_CAND || f_u32(h_ov_cand[GUARD + n_id + i]) != POISON_F32_CAND) {
                        ok = false; why = "ids/out_val guard clobbered";
                    }
                }
                // 2. ENTIRE capped logits buffer (including padding!) 0-ULP bit-exact
                for (size_t i = 0; i < n_lg && ok; ++i) {
                    const uint32_t bi = f_u32(h_lg_inc[GUARD + i]);
                    const uint32_t bc = f_u32(h_lg_cand[GUARD + i]);
                    if (bi != bc) {
                        ok = false; why = "logits 0-ULP mismatch";
                        std::fprintf(stderr, "  LOGIT DIFF case=%zu i=%zu inc=0x%08x cand=0x%08x\n", ci, i, bi, bc);
                    }
                }
                // 3. Pass-1 scratch (pv, pi) 0-ULP bit-exact (allow differing qNaN payload only when both pv are NaN)
                for (size_t i = 0; i < n_sc && ok; ++i) {
                    const bool pv_same = (f_u32(h_pv_inc[GUARD + i]) == f_u32(h_pv_cand[GUARD + i])) ||
                                         (std::isnan(h_pv_inc[GUARD + i]) && std::isnan(h_pv_cand[GUARD + i]));
                    if (!pv_same || h_pi_inc[GUARD + i] != h_pi_cand[GUARD + i]) {
                        ok = false; why = "pv/pi scratch mismatch";
                        std::fprintf(stderr, "  PV/PI DIFF case=%zu i=%zu pv=(0x%08x,0x%08x) pi=(%d,%d)\n",
                                     ci, i, f_u32(h_pv_inc[GUARD + i]), f_u32(h_pv_cand[GUARD + i]),
                                     h_pi_inc[GUARD + i], h_pi_cand[GUARD + i]);
                    }
                }
                // 4. Final out_ids & out_val 0-ULP bit-exact + literal adversarial expectations!
                for (size_t r = 0; r < n_id && ok; ++r) {
                    if (h_id_inc[GUARD + r] != h_id_cand[GUARD + r]) {
                        ok = false; why = "out_ids mismatch";
                        std::fprintf(stderr, "  ID DIFF case=%zu r=%zu inc=%d cand=%d\n",
                                     ci, r, h_id_inc[GUARD + r], h_id_cand[GUARD + r]);
                    }
#ifndef INK_WIDE_MULTI
                    const bool ov_same = (f_u32(h_ov_inc[GUARD + r]) == f_u32(h_ov_cand[GUARD + r])) ||
                                         (std::isnan(h_ov_inc[GUARD + r]) && std::isnan(h_ov_cand[GUARD + r]));
                    if (c.use_out_val && !ov_same) {
                        ok = false; why = "out_val mismatch";
                    }
#endif
                    if (!c.use_out_val && f_u32(h_ov_cand[GUARD + r]) != POISON_F32_CAND) {
                        ok = false; why = "unused out_val clobbered";
                    }
                }
                // Explicit adversarial assertions on row 0 (capped tie -> first index), row 1 (col 0), row 2 (vocab-1)
                if (ok) {
                    const int span = wsam::pass1_span(c.vocab);
                    const int want_r0 = std::min(c.vocab - 1, span * 3 + 17);
                    if (h_id_cand[GUARD + 0] != want_r0) {
                        ok = false; why = "row 0 saturated softcap tie picked wrong index";
                    }
                    if (c.nrows >= 2 && h_id_cand[GUARD + 1] != 0) {
                        ok = false; why = "row 1 WG-boundary tie did not pick col 0";
                    }
                    if (c.nrows >= 3 && h_id_cand[GUARD + 2] != c.vocab - 1) {
                        ok = false; why = "row 2 vocab-1 max failed (or read padding!)";
                    }
                }

                if (ok) {
                    ++pass;
                    std::printf("  PASS case %zu: nrows=%2d vocab=%6d ld=%6d cap=%.0f out_val=%d (0-ULP logits+pv+pi+ids)\n",
                                ci, c.nrows, c.vocab, c.ld, c.cap, c.use_out_val ? 1 : 0);
                } else {
                    ++fail;
                    std::fprintf(stderr, "  FAIL case %zu (nrows=%d vocab=%d ld=%d): %s\n",
                                 ci, c.nrows, c.vocab, c.ld, why);
                }
            }

            wait_checked(d.q, &skip_free);
        } // <-- ALL DevBufs & QueueDrainGuards destroyed and drained BEFORE checking skip_free!

        if (skip_free) return 1;
        std::printf("\ntest_wide_softcap_argmax [%s]: %d PASS, %d FAIL\n", fma_tag, pass, fail);
        return fail == 0 ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
