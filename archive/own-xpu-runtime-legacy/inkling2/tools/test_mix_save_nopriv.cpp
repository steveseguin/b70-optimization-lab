// test_mix_save_nopriv.cpp: Exhaustive host + GPU 0-ULP correctness, plan-validation, mutation, and 0 B priv/spill
// resource-gate test for Mega-Win #58C (src/mix_save_nopriv.hpp, namespace ink::mixsnp).
//
// Syntax check (FMA and -DINK_NO_FMA):
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 tools/test_mix_save_nopriv.cpp
//   icpx -fsycl -std=c++20 -fsyntax-only -fsycl-targets=intel_gpu_bmg_g31 -DINK_NO_FMA tools/test_mix_save_nopriv.cpp
//
// Usage (after AOT build):
//   ZES_ENABLE_SYSMAN=1 test_mix_save_nopriv [card=0]
//
// Hardware safety: Card 0 default, ZERO P2P, ZERO pinned/USM-host/shared memory, live Sysman VRAM preflight
// (+256 MiB margin, refuses if Sysman free memory is NOT LIVE), <=32 MiB chunked uploads, direct
// sycl::aligned_alloc_device/free with shared skip_free QueueDrainGuard, explicit inner scope cleanup BEFORE
// exit status check, distinct finite canary poisons on physical prefix/suffix guards.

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

#include "../src/mix_save_nopriv.hpp"

using namespace ink;

namespace {

constexpr int E = mixsnp::E;           // 2304
constexpr int T_CAP = 16;
constexpr int NQA_CAP = 64;
constexpr int SLOT_CAP = 12;
constexpr size_t LD_PAD = 2368u;
constexpr size_t GUARD = 64u;          // 256 B (f32) / 128 B (u16) -> preserves 64B alignment
constexpr size_t UPLOAD_CHUNK = 32u * 1024u * 1024u;
constexpr size_t VRAM_MARGIN_BYTES = 256u * 1024u * 1024u;
constexpr uint32_t POISON_REF_U32 = 0x41234567u;
constexpr uint32_t POISON_CAND_U32 = 0x41765432u;
constexpr uint32_t POISON_GUARD_U32 = 0x42654321u;
constexpr uint16_t POISON_REF_U16 = 0xA55Au;
constexpr uint16_t POISON_CAND_U16 = 0x5AA5u;
constexpr uint16_t POISON_GUARD_U16 = 0x3C3Cu;
constexpr uint32_t WARM_TRIG_U32 = 0x9e3779b9u;

inline float u32_f(uint32_t u) noexcept { return std::bit_cast<float>(u); }
inline uint32_t f_u32(float f) noexcept { return std::bit_cast<uint32_t>(f); }
inline uint32_t ordered_f32_u32(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    if ((u & 0x7fffffffu) == 0u) return 0x80000000u; // map +0.0f and -0.0f to identical numerical rank
    return (u & 0x80000000u) ? (0x80000000u - (u & 0x7fffffffu)) : (0x80000000u + u);
}
inline bool is_f32_subnormal(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    return (u & 0x7f800000u) == 0u && (u & 0x007fffffu) != 0u;
}

inline void wait_checked(sycl::queue &q, bool *skip_free) {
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
        throw std::invalid_argument(std::string(what) + "='" + s + "': expected integer in [" +
                                    std::to_string(lo) + ", " + std::to_string(hi) + "]");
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

// ---- Stage 0A: Host Plan Validation & Mutation Tests -----------------------------------------------------------

bool run_host_plan_and_mutation_tests(int &pass, int &fail) {
    std::printf("\n=== Stage 0A: Host SavePlan Validation & Mutation Tests ===\n");
    constexpr int NQA = 59;
    std::mt19937 rng(0x58C10001u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    alignas(64) std::vector<float> st(static_cast<size_t>(SLOT_CAP) * T_CAP * LD_PAD);
    for (float &v : st) v = dist(rng);
    std::vector<float> qbuf(static_cast<size_t>(NQA) * E);
    for (float &v : qbuf) v = dist(rng);
    std::vector<uint64_t> qall(NQA);
    std::vector<size_t> qext(NQA, static_cast<size_t>(E));
    for (int q = 0; q < NQA; ++q) {
        qall[static_cast<size_t>(q)] =
            static_cast<uint64_t>(reinterpret_cast<uintptr_t>(qbuf.data() + static_cast<size_t>(q) * E));
    }
    std::vector<float> wbuf(3u * E);
    for (float &v : wbuf) v = 0.5f + 0.5f * dist(rng);

    std::vector<float> tinv(static_cast<size_t>(SLOT_CAP) * T_CAP, u32_f(POISON_REF_U32));
    std::vector<float> tsc(static_cast<size_t>(SLOT_CAP) * T_CAP * NQA, u32_f(POISON_REF_U32));
    std::vector<float> out(3u * 8u * E, u32_f(POISON_REF_U32));
    std::vector<float> y(3u * 8u * E, u32_f(POISON_REF_U32));
    std::vector<float> yl(3u * 8u * xlane_floats(E), u32_f(POISON_REF_U32));
    std::vector<uint16_t> yp(3u * 3u * E, POISON_REF_U16);
    std::vector<uint32_t> warm_mem(1024u, 0u);
    warm_mem[0] = WARM_TRIG_U32;
    uint32_t sink = 0u;

    auto mk_spec = [&](int ns, int nq, int ntok, bool norm, bool warm, int mk, int t0) {
        mixsnp::SaveSpec s{};
        s.ns = ns;
        s.nq = nq;
        s.qi0 = 4;
        s.t0 = t0;
        s.ntok = ntok;
        s.n = E;
        s.T = T_CAP;
        s.NQA = NQA;
        s.slot_cap = SLOT_CAP;
        s.mk_slot = mk;
        s.ld = LD_PAD;
        s.norm = norm;
        s.eps = 1e-6f;
        for (int i = 0; i < ns; ++i) s.st[i] = st.data() + static_cast<size_t>(i) * T_CAP * LD_PAD;
        for (int i = 0; i < ns - 1; ++i) s.slot[i] = i;
        s.query = (nq > 0) ? (qbuf.data() + 4u * E) : nullptr;
        s.tinv = tinv.data();
        s.tsc = tsc.data();
        s.qall = qall.data();
        s.qall_host = qall.data();
        s.qall_host_count = qall.size();
        s.qall_ext = qext.data();
        if (!norm && nq > 0) s.out = out.data();
        if (norm) {
            for (int j = 0; j < nq; ++j) {
                s.w[j] = wbuf.data() + static_cast<size_t>(j) * E;
                s.y[j] = y.data() + static_cast<size_t>(j) * 8u * E;
                s.yl[j] = yl.data() + static_cast<size_t>(j) * 8u * xlane_floats(E);
                if (ntok == 1) s.yp[j] = yp.data() + static_cast<size_t>(j) * 3u * E;
            }
        }
        if (warm) {
            s.nW = 1;
            s.sink = &sink;
            s.wk = 1;
            s.wp[0] = reinterpret_cast<const uint8_t *>(warm_mem.data());
            s.wn[0] = warm_mem.size() * sizeof(uint32_t);
        }
        return s;
    };

    auto check_pos = [&](const mixsnp::SaveSpec &s, mixsnp::SaveKind want_k, const char *tag) {
        const mixsnp::SaveRoute r = mixsnp::save_decide(s);
        bool ok = (r.route == mixsnp::SaveRouteKind::LIVE && r.live && r.kind == want_k);
        if (ok) {
            try {
                const auto p = mixsnp::SavePlan::make(s);
                ok = (p.kind() == want_k && p.groups() == p.nA() + p.nB() + p.nW());
            } catch (...) {
                ok = false;
            }
        }
        if (ok) ++pass;
        else {
            ++fail;
            std::printf("  FAIL pos %-32s why=%s\n", tag, r.why ? r.why : "null");
        }
    };

    auto check_neg = [&](const mixsnp::SaveSpec &s, mixsnp::SaveRouteKind want_r, const char *tag) {
        const mixsnp::SaveRoute r = mixsnp::save_decide(s);
        bool threw = false;
        try {
            (void)mixsnp::SavePlan::make(s);
        } catch (const std::invalid_argument &) {
            threw = true;
        }
        const bool ok = (r.route == want_r && !r.live && threw);
        if (ok) ++pass;
        else {
            ++fail;
            std::printf("  FAIL neg %-32s route=%d want=%d threw=%d why=%s\n", tag, static_cast<int>(r.route),
                        static_cast<int>(want_r), threw ? 1 : 0, r.why ? r.why : "null");
        }
    };

    // Positive plan checks across all 3 families (including SAVE_ONLY with mk_slot == 0, matching app 0!)
    check_pos(mk_spec(1, 0, 1, false, false, 0, 0), mixsnp::SaveKind::SAVE_ONLY, "pos_save_only_mk0");
    check_pos(mk_spec(1, 0, 1, false, false, 6, 0), mixsnp::SaveKind::SAVE_ONLY, "pos_save_only_nowarm");
    check_pos(mk_spec(1, 0, 8, false, true, 6, 2), mixsnp::SaveKind::SAVE_ONLY, "pos_save_only_warm");
    for (int ns = 2; ns <= 5; ++ns) {
        check_pos(mk_spec(ns, 1, 1, false, true, 7, 0), mixsnp::SaveKind::OUT_SAVE, "pos_out_save");
        check_pos(mk_spec(ns, 3, 4, true, false, 7, 2), mixsnp::SaveKind::NORM_SAVE, "pos_norm_save");
    }

    // Negative MALFORMED checks
    { auto s = mk_spec(2, 1, 1, false, false, 0, 0); check_neg(s, mixsnp::SaveRouteKind::MALFORMED, "mk_eq_live_slot"); }
    {
        // ns=2 with live slot[0]=1 and default unread slot[1]=0; mk_slot=0 races incumbent fast path slot[0..3]!
        auto s = mk_spec(2, 1, 1, false, false, 0, 0);
        s.slot[0] = 1;
        s.slot[1] = 0;
        check_neg(s, mixsnp::SaveRouteKind::MALFORMED, "mk_eq_inc_fastpath_slot");
    }
    { auto s = mk_spec(2, 1, 1, false, false, SLOT_CAP, 0); check_neg(s, mixsnp::SaveRouteKind::MALFORMED, "mk_oob"); }
    { auto s = mk_spec(2, 1, 1, false, false, 7, 0); s.qall = nullptr; check_neg(s, mixsnp::SaveRouteKind::MALFORMED, "null_qall"); }
    { auto s = mk_spec(2, 1, 1, false, false, 7, 0); s.tinv = s.tsc; check_neg(s, mixsnp::SaveRouteKind::MALFORMED, "tinv_eq_tsc_overlap"); }
    { auto s = mk_spec(2, 1, 1, false, false, 7, 0); s.tinv = s.tsc + 4; check_neg(s, mixsnp::SaveRouteKind::MALFORMED, "tinv_partial_tsc_overlap"); }
    { auto s = mk_spec(2, 1, 1, false, false, 7, 0); s.qall_host_count = static_cast<size_t>(NQA - 1); check_neg(s, mixsnp::SaveRouteKind::MALFORMED, "qall_host_count_short"); }
    { auto s = mk_spec(2, 1, 1, false, false, 7, 0); s.qall_host_count = 0u; check_neg(s, mixsnp::SaveRouteKind::MALFORMED, "qall_host_count_zero"); }
    { auto s = mk_spec(2, 1, 1, false, false, 7, 0); s.qall_host = nullptr; check_neg(s, mixsnp::SaveRouteKind::MALFORMED, "qall_ext_without_host"); }
    { auto s = mk_spec(2, 1, 1, false, false, 7, 0); s.t0 = T_CAP; check_neg(s, mixsnp::SaveRouteKind::MALFORMED, "t0_oob"); }
    { auto s = mk_spec(2, 3, 1, false, false, 7, 0); s.qi0 = NQA - 1; check_neg(s, mixsnp::SaveRouteKind::MALFORMED, "qi0_oob"); }
    { auto s = mk_spec(2, 1, 2, true, false, 7, 0); s.yp[0] = yp.data(); check_neg(s, mixsnp::SaveRouteKind::MALFORMED, "yp_multi_tok"); }
    { auto s = mk_spec(2, 1, 1, true, false, 7, 0); s.eps = -1e-6f; check_neg(s, mixsnp::SaveRouteKind::MALFORMED, "neg_eps"); }
    { auto s = mk_spec(2, 1, 1, false, true, 7, 0); s.sink = nullptr; check_neg(s, mixsnp::SaveRouteKind::MALFORMED, "warm_null_sink"); }
    { auto s = mk_spec(2, 1, 1, false, true, 7, 0); s.wn[0] = 0; check_neg(s, mixsnp::SaveRouteKind::MALFORMED, "warm_empty_range"); }
    { auto s = mk_spec(2, 1, 1, false, false, 7, 0); s.out = const_cast<float *>(s.st[0]); check_neg(s, mixsnp::SaveRouteKind::MALFORMED, "out_overlaps_state"); }
    { auto s = mk_spec(2, 2, 1, true, false, 7, 0); s.y[1] = s.y[0]; check_neg(s, mixsnp::SaveRouteKind::MALFORMED, "y0_overlaps_y1"); }
    {
        auto s = mk_spec(2, 1, 1, false, false, 7, 0);
        std::vector<uint64_t> bq = qall;
        bq[3] = static_cast<uint64_t>(reinterpret_cast<uintptr_t>(out.data()));
        s.qall_host = bq.data();
        check_neg(s, mixsnp::SaveRouteKind::MALFORMED, "qall_overlaps_out");
    }
    {
        auto s = mk_spec(2, 1, 1, false, false, 7, 0);
        std::vector<size_t> be = qext;
        be[5] = static_cast<size_t>(E - 1);
        s.qall_ext = be.data();
        check_neg(s, mixsnp::SaveRouteKind::MALFORMED, "qall_ext_too_small");
    }

    // Negative FALLBACK checks
    { auto s = mk_spec(2, 1, 1, false, false, -1, 0); check_neg(s, mixsnp::SaveRouteKind::FALLBACK, "mk_neg1"); }
    { auto s = mk_spec(2, 1, 1, false, false, 7, 0); s.n = 2048; check_neg(s, mixsnp::SaveRouteKind::FALLBACK, "n_not_2304"); }
    { auto s = mk_spec(1, 0, 1, false, false, 7, 0); s.ns = 2; s.st[1] = st.data() + static_cast<size_t>(T_CAP) * LD_PAD; check_neg(s, mixsnp::SaveRouteKind::FALLBACK, "saveonly_ns2"); }
    { auto s = mk_spec(1, 0, 1, false, false, 7, 0); s.out = out.data(); check_neg(s, mixsnp::SaveRouteKind::FALLBACK, "saveonly_has_out"); }
    { auto s = mk_spec(2, 1, mixsnp::NTOK_MAX + 1, false, false, 7, 0); check_neg(s, mixsnp::SaveRouteKind::FALLBACK, "ntok_gt_max"); }
    { auto s = mk_spec(2, 1, 1, false, false, 7, 0); s.ld = static_cast<size_t>(E + 2); check_neg(s, mixsnp::SaveRouteKind::FALLBACK, "ld_not_mul4"); }
    { auto s = mk_spec(2, 1, 1, false, false, 7, 0); s.out = out.data() + 1; check_neg(s, mixsnp::SaveRouteKind::FALLBACK, "out_unaligned_16"); }
    { auto s = mk_spec(2, 1, 1, false, false, 7, 0); s.out = nullptr; check_neg(s, mixsnp::SaveRouteKind::FALLBACK, "out_null"); }
    {
        auto s = mk_spec(2, 1, 1, true, false, 7, 0);
        s.y[0] = nullptr; s.yl[0] = nullptr; s.yp[0] = nullptr; s.out = nullptr;
        check_neg(s, mixsnp::SaveRouteKind::FALLBACK, "norm_no_dst");
    }

    // Host reference parity + 4 mutation tests (MUT 1..4 MUST be caught)
    for (int sl = 0; sl < 4; ++sl) {
        auto s = mk_spec(1, 0, 8, false, false, sl, 0);
        s.st[0] = st.data() + static_cast<size_t>(sl) * T_CAP * LD_PAD;
        mixsnp::host::eval_incumbent_ref(mixsnp::SavePlan::make(s));
    }
    {
        auto sref = mk_spec(3, 3, 2, true, false, 8, 1);
        std::vector<float> tinv_r = tinv, tsc_r = tsc, y_r = y, yl_r = yl;
        sref.tinv = tinv_r.data();
        sref.tsc = tsc_r.data();
        for (int j = 0; j < 3; ++j) {
            sref.y[j] = y_r.data() + static_cast<size_t>(j) * 8u * E;
            sref.yl[j] = yl_r.data() + static_cast<size_t>(j) * 8u * xlane_floats(E);
        }
        mixsnp::host::eval_incumbent_ref(mixsnp::SavePlan::make(sref));

        auto test_mut = [&](auto fn, bool expect_equal, const char *tag) {
            std::vector<float> ti = tinv, ts = tsc, yy = y, yyl = yl;
            auto sc = mk_spec(3, 3, 2, true, false, 8, 1);
            sc.tinv = ti.data();
            sc.tsc = ts.data();
            for (int j = 0; j < 3; ++j) {
                sc.y[j] = yy.data() + static_cast<size_t>(j) * 8u * E;
                sc.yl[j] = yyl.data() + static_cast<size_t>(j) * 8u * xlane_floats(E);
            }
            fn(mixsnp::SavePlan::make(sc));
            const bool eq = (std::memcmp(ti.data(), tinv_r.data(), ti.size() * 4) == 0 &&
                             std::memcmp(ts.data(), tsc_r.data(), ts.size() * 4) == 0 &&
                             std::memcmp(yy.data(), y_r.data(), yy.size() * 4) == 0 &&
                             std::memcmp(yyl.data(), yl_r.data(), yyl.size() * 4) == 0);
            if (eq == expect_equal) ++pass;
            else {
                ++fail;
                std::printf("  FAIL host_mut %-20s eq=%d expect=%d\n", tag, eq ? 1 : 0, expect_equal ? 1 : 0);
            }
        };
        test_mut([](const mixsnp::SavePlan &p) { mixsnp::host::eval_nopriv_ref<0>(p); }, true, "MUT0_exact");
        test_mut([](const mixsnp::SavePlan &p) { mixsnp::host::eval_nopriv_ref<1>(p); }, false, "MUT1_skip_last_q");
        test_mut([](const mixsnp::SavePlan &p) { mixsnp::host::eval_nopriv_ref<2>(p); }, false, "MUT2_drop_cis_eps");
        test_mut([](const mixsnp::SavePlan &p) { mixsnp::host::eval_nopriv_ref<3>(p); }, false, "MUT3_rev_state_ord");
        test_mut([](const mixsnp::SavePlan &p) { mixsnp::host::eval_nopriv_ref<4>(p); }, false, "MUT4_bad_sel3");
    }

    std::printf("Stage 0A summary: %d PASS, %d FAIL\n", pass, fail);
    return fail == 0;
}

// ---- Stage 1: GPU Resource Gate (ALL 18 candidate kernels: 0 B priv, 0 B spill, max_wg >= 256) -----------------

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
            std::printf("R. %-44s args=%2u  private=%4zu B  spill=UNSUPPORTED  max_wg=%zu\n",
                        label, nargs, res.priv, res.max_wg);
            res.ok = false;
            return res;
        }
        res.spill = k.get_info<sycl::ext::intel::info::kernel_device_specific::spill_memory_size>(d.dev);
        std::printf("R. %-44s args=%2u  private=%4zu B  spill=%zu B  max_wg=%zu\n",
                    label, nargs, res.priv, res.spill, res.max_wg);
        res.ok = true;
        return res;
    } catch (const std::exception &e) {
        std::printf("R. %-44s query_err=%s\n", label, e.what());
        res.ok = false;
        return res;
    }
}

bool check_resource_gate(Device &d) {
    std::printf("\n=== Stage 1: Resource Gate (ALL 18 kernels: 0 B private / 0 B spill / max_wg >= 256) ===\n");
    bool all_ok = true;
    auto check_one = [&](const KernelRes &r, const char *name) {
        if (!r.ok || r.priv != 0u || r.spill != 0u || r.max_wg < static_cast<size_t>(mixsnp::WG)) {
            std::printf("  FAIL resource gate on %s: ok=%d priv=%zu spill=%zu max_wg=%zu\n",
                        name, r.ok ? 1 : 0, r.priv, r.spill, r.max_wg);
            all_ok = false;
        }
    };
    check_one(query_kernel_res<mixsnp::MixSaveOnlyNoPrivK<false>>(d, "MixSaveOnlyNoPrivK<false>"), "MixSaveOnlyNoPrivK<false>");
    check_one(query_kernel_res<mixsnp::MixSaveOnlyNoPrivK<true>>(d, "MixSaveOnlyNoPrivK<true>"), "MixSaveOnlyNoPrivK<true>");
    check_one(query_kernel_res<mixsnp::MixOutSaveNoPrivK<2, false>>(d, "MixOutSaveNoPrivK<2,false>"), "MixOutSaveNoPrivK<2,false>");
    check_one(query_kernel_res<mixsnp::MixOutSaveNoPrivK<3, false>>(d, "MixOutSaveNoPrivK<3,false>"), "MixOutSaveNoPrivK<3,false>");
    check_one(query_kernel_res<mixsnp::MixOutSaveNoPrivK<4, false>>(d, "MixOutSaveNoPrivK<4,false>"), "MixOutSaveNoPrivK<4,false>");
    check_one(query_kernel_res<mixsnp::MixOutSaveNoPrivK<5, false>>(d, "MixOutSaveNoPrivK<5,false>"), "MixOutSaveNoPrivK<5,false>");
    check_one(query_kernel_res<mixsnp::MixOutSaveNoPrivK<2, true>>(d, "MixOutSaveNoPrivK<2,true>"), "MixOutSaveNoPrivK<2,true>");
    check_one(query_kernel_res<mixsnp::MixOutSaveNoPrivK<3, true>>(d, "MixOutSaveNoPrivK<3,true>"), "MixOutSaveNoPrivK<3,true>");
    check_one(query_kernel_res<mixsnp::MixOutSaveNoPrivK<4, true>>(d, "MixOutSaveNoPrivK<4,true>"), "MixOutSaveNoPrivK<4,true>");
    check_one(query_kernel_res<mixsnp::MixOutSaveNoPrivK<5, true>>(d, "MixOutSaveNoPrivK<5,true>"), "MixOutSaveNoPrivK<5,true>");
    check_one(query_kernel_res<mixsnp::MixNormSaveNoPrivK<2, false>>(d, "MixNormSaveNoPrivK<2,false>"), "MixNormSaveNoPrivK<2,false>");
    check_one(query_kernel_res<mixsnp::MixNormSaveNoPrivK<3, false>>(d, "MixNormSaveNoPrivK<3,false>"), "MixNormSaveNoPrivK<3,false>");
    check_one(query_kernel_res<mixsnp::MixNormSaveNoPrivK<4, false>>(d, "MixNormSaveNoPrivK<4,false>"), "MixNormSaveNoPrivK<4,false>");
    check_one(query_kernel_res<mixsnp::MixNormSaveNoPrivK<5, false>>(d, "MixNormSaveNoPrivK<5,false>"), "MixNormSaveNoPrivK<5,false>");
    check_one(query_kernel_res<mixsnp::MixNormSaveNoPrivK<2, true>>(d, "MixNormSaveNoPrivK<2,true>"), "MixNormSaveNoPrivK<2,true>");
    check_one(query_kernel_res<mixsnp::MixNormSaveNoPrivK<3, true>>(d, "MixNormSaveNoPrivK<3,true>"), "MixNormSaveNoPrivK<3,true>");
    check_one(query_kernel_res<mixsnp::MixNormSaveNoPrivK<4, true>>(d, "MixNormSaveNoPrivK<4,true>"), "MixNormSaveNoPrivK<4,true>");
    check_one(query_kernel_res<mixsnp::MixNormSaveNoPrivK<5, true>>(d, "MixNormSaveNoPrivK<5,true>"), "MixNormSaveNoPrivK<5,true>");
    std::printf("Resource gate: %s\n", all_ok ? "PASS (18/18 kernels 0 B priv, 0 B spill)" : "FAIL");
    return all_ok;
}

} // namespace

int main(int argc, char **argv) {
#ifdef INK_NO_FMA
    const char *fma_tag = "NO_FMA";
#else
    const char *fma_tag = "FMA";
#endif
    try {
        const int card = (argc > 1) ? parse_strict_int("card", argv[1], 0, 15) : 0;
        int pass = 0, fail = 0;

        if (!run_host_plan_and_mutation_tests(pass, fail)) {
            std::printf("\ntest_mix_save_nopriv [%s]: %d PASS, %d FAIL (aborted after host failures)\n",
                        fma_tag, pass, fail);
            return 1;
        }

        Device d(card);
        std::printf("test_mix_save_nopriv [%s] on card %d (%s)\n", fma_tag, card,
                    d.dev.get_info<sycl::info::device::name>().c_str());

        // Live Sysman VRAM preflight (fail-closed: refuse if Sysman free memory is NOT LIVE!)
        size_t live_free = 0;
        if (!d.free_mem_opt(live_free)) {
            std::fprintf(stderr, "FATAL: Sysman live free VRAM is NOT LIVE (run with ZES_ENABLE_SYSMAN=1)\n");
            return 1;
        }
        constexpr size_t NEED_BYTES = 32u * 1024u * 1024u;
        std::printf("VRAM preflight: live_free=%.1f MiB, need=%.1f MiB + %.1f MiB margin\n",
                    static_cast<double>(live_free) / 1048576.0,
                    static_cast<double>(NEED_BYTES) / 1048576.0,
                    static_cast<double>(VRAM_MARGIN_BYTES) / 1048576.0);
        if (live_free < NEED_BYTES + VRAM_MARGIN_BYTES) {
            std::fprintf(stderr, "FATAL: insufficient live free VRAM\n");
            return 1;
        }

        if (!check_resource_gate(d)) {
            ++fail;
            std::printf("\ntest_mix_save_nopriv [%s]: %d PASS, %d FAIL\n", fma_tag, pass, fail);
            return 1;
        }
        ++pass;

        bool skip_free = false;
        { // Explicit inner scope: ALL DevBufs & QueueDrainGuards destroy & drain BEFORE skip_free check!
            std::mt19937 rng(0x58C20260u);
            std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

            const size_t st_slot_elems = static_cast<size_t>(T_CAP) * LD_PAD;
            const size_t st_total = static_cast<size_t>(SLOT_CAP) * st_slot_elems;
            const size_t q_total = static_cast<size_t>(NQA_CAP) * E;
            const size_t w_total = 3u * static_cast<size_t>(E);
            const size_t tinv_elems = static_cast<size_t>(SLOT_CAP) * T_CAP;
            const size_t tsc_elems = static_cast<size_t>(SLOT_CAP) * T_CAP * NQA_CAP;
            const size_t out_elems = 3u * 8u * static_cast<size_t>(E);
            const size_t yl_stride = 8u * xlane_floats(E);
            const size_t yl_elems = 3u * yl_stride;
            const size_t yp_stride = 3u * static_cast<size_t>(E);
            const size_t yp_elems = 3u * yp_stride;
            const size_t warm_words = 16u * 1024u;

            const size_t xlf = xlane_floats(E);
            std::vector<uint8_t> yl_live_col(xlf, 0u);
            for (int i = 0; i < E; ++i) yl_live_col[xlane_at(i)] = 1u;

            std::vector<float> h_st(st_total);
            for (float &v : h_st) v = dist(rng);
            // Special edge values in slot 4 row 0 & row 3 (signed zeros, subnormals, large values)
            {
                float *row0 = h_st.data() + 4u * st_slot_elems;
                row0[0] = -0.0f;
                row0[1] = 0.0f;
                row0[2] = 1e-38f;
                row0[3] = -1e-38f;
                row0[4] = 1e4f;
                row0[5] = -1e4f;
                float *row3 = h_st.data() + 4u * st_slot_elems + 3u * LD_PAD;
                for (int i = 0; i < E; ++i) row3[i] = (i & 1) ? -0.0f : 0.0f;
            }
            // Isolated subnormal output fixture in slot 5 (st * cis ~ 1e-41f / 1e-39f; post-norm y ~ 1e-39f -> FP_SUBNORMAL!)
            {
                float *row0 = h_st.data() + 5u * st_slot_elems;
                for (int i = 0; i < E; ++i) {
                    const int m = i % 6;
                    row0[i] = (m == 0) ? 1e-44f : (m == 1) ? -1e-44f : (m == 2) ? 1e-42f
                            : (m == 3) ? -1e-42f : (m == 4) ? 0.0f : -0.0f;
                }
            }
            std::vector<float> h_q(q_total);
            for (float &v : h_q) v = dist(rng);
            std::vector<float> h_w(w_total);
            for (float &v : h_w) v = 0.5f + 0.5f * dist(rng);
            // Single-writer warm fixture (gid=0 only) for race-free incumbent fz::mix_fused comparison!
            std::vector<uint32_t> h_warm(warm_words, 0u);
            h_warm[0] = WARM_TRIG_U32;
            // Two-writer warm fixture (gid=0 AND gid=1) for candidate-only atomic_ref sink test!
            std::vector<uint32_t> h_warm2(warm_words, 0u);
            h_warm2[0] = WARM_TRIG_U32;
            h_warm2[8] = WARM_TRIG_U32;

            DevBuf<float> d_st(d.q, st_total, &skip_free);
            DevBuf<float> d_q(d.q, q_total, &skip_free);
            DevBuf<float> d_w(d.q, w_total, &skip_free);
            DevBuf<uint64_t> d_qall(d.q, NQA_CAP, &skip_free);
            DevBuf<uint32_t> d_warm(d.q, warm_words, &skip_free);
            DevBuf<uint32_t> d_warm2(d.q, warm_words, &skip_free);
            DevBuf<uint32_t> d_sink_ref(d.q, 1u, &skip_free);
            DevBuf<uint32_t> d_sink_cand(d.q, 1u, &skip_free);

            DevBuf<float> d_tinv_ref(d.q, GUARD + tinv_elems + GUARD, &skip_free);
            DevBuf<float> d_tinv_cand(d.q, GUARD + tinv_elems + GUARD, &skip_free);
            DevBuf<float> d_tsc_ref(d.q, GUARD + tsc_elems + GUARD, &skip_free);
            DevBuf<float> d_tsc_cand(d.q, GUARD + tsc_elems + GUARD, &skip_free);
            DevBuf<float> d_out_ref(d.q, GUARD + out_elems + GUARD, &skip_free);
            DevBuf<float> d_out_cand(d.q, GUARD + out_elems + GUARD, &skip_free);
            DevBuf<float> d_y_ref(d.q, GUARD + out_elems + GUARD, &skip_free);
            DevBuf<float> d_y_cand(d.q, GUARD + out_elems + GUARD, &skip_free);
            DevBuf<float> d_yl_ref(d.q, GUARD + yl_elems + GUARD, &skip_free);
            DevBuf<float> d_yl_cand(d.q, GUARD + yl_elems + GUARD, &skip_free);
            DevBuf<uint16_t> d_yp_ref(d.q, GUARD + yp_elems + GUARD, &skip_free);
            DevBuf<uint16_t> d_yp_cand(d.q, GUARD + yp_elems + GUARD, &skip_free);

            upload_chunked(d.q, d_st.data(), h_st.data(), st_total, &skip_free);
            upload_chunked(d.q, d_q.data(), h_q.data(), q_total, &skip_free);
            upload_chunked(d.q, d_w.data(), h_w.data(), w_total, &skip_free);
            upload_chunked(d.q, d_warm.data(), h_warm.data(), warm_words, &skip_free);
            upload_chunked(d.q, d_warm2.data(), h_warm2.data(), warm_words, &skip_free);

            std::vector<uint64_t> h_qall_dev(NQA_CAP), h_qall_host_cpu(NQA_CAP);
            std::vector<size_t> h_qext(NQA_CAP, static_cast<size_t>(E));
            for (int q = 0; q < NQA_CAP; ++q) {
                h_qall_dev[static_cast<size_t>(q)] =
                    static_cast<uint64_t>(reinterpret_cast<uintptr_t>(d_q.data() + static_cast<size_t>(q) * E));
                h_qall_host_cpu[static_cast<size_t>(q)] =
                    static_cast<uint64_t>(reinterpret_cast<uintptr_t>(h_q.data() + static_cast<size_t>(q) * E));
            }
            upload_chunked(d.q, d_qall.data(), h_qall_dev.data(), NQA_CAP, &skip_free);

            auto make_poison_f = [&](size_t inner, uint32_t body_p) {
                std::vector<float> v(GUARD + inner + GUARD, u32_f(body_p));
                for (size_t i = 0; i < GUARD; ++i) {
                    v[i] = u32_f(POISON_GUARD_U32);
                    v[v.size() - GUARD + i] = u32_f(POISON_GUARD_U32);
                }
                return v;
            };
            auto make_poison_u16 = [&](size_t inner, uint16_t body_p) {
                std::vector<uint16_t> v(GUARD + inner + GUARD, body_p);
                for (size_t i = 0; i < GUARD; ++i) {
                    v[i] = POISON_GUARD_U16;
                    v[v.size() - GUARD + i] = POISON_GUARD_U16;
                }
                return v;
            };

            std::printf("\n=== Stage 2: GPU 0-ULP Exactness vs fz::mix_fused_v<9> AND CPU Reference ===\n");

            struct CaseSpec {
                const char *name;
                int ns;
                int nq;
                int ntok;
                int nqa;
                int t0;
                int qi0;
                int mk;
                size_t ld;
                bool norm;
                bool use_out;
                bool use_w;
                bool use_yl;
                bool use_yp;
                bool warm;
                int edge_mode; // 0=normal, 1=slot 4 edge cur, 2=slot 5 subnormal all states
            };

            std::vector<CaseSpec> cases = {
                // Family 1: MixSaveOnlyNoPrivK<false/true> (including mk_slot=0 matching app 0!)
                {"SaveOnly_M1_mk0_NQA56_nowarm", 1, 0, 1, 56, 0, 0, 0, E, false, false, false, false, false, false, 0},
                {"SaveOnly_M1_NQA56_nowarm", 1, 0, 1, 56, 0, 0, 6, E, false, false, false, false, false, false, 0},
                {"SaveOnly_M8_NQA56_nowarm", 1, 0, 8, 56, 0, 0, 6, E, false, false, false, false, false, false, 1},
                {"SaveOnly_M4_NQA59_pad_t03", 1, 0, 4, 59, 3, 0, 7, LD_PAD, false, false, false, false, false, false, 1},
                {"SaveOnly_M1_NQA59_warm", 1, 0, 1, 59, 0, 0, 8, E, false, false, false, false, false, true, 0},
                // Family 2: MixOutSaveNoPrivK<2..5, false/true> covering M=1..8 + subnormal output
                {"OutSave_ns2_M1_nq1_warm", 2, 1, 1, 56, 0, 3, 6, E, false, true, false, false, false, true, 0},
                {"OutSave_ns2_M1_subnormal_out", 2, 1, 1, 56, 0, 3, 7, E, false, true, false, false, false, false, 2},
                {"OutSave_ns3_M1_nq3_warm", 3, 3, 1, 56, 1, 5, 7, E, false, true, false, false, false, true, 0},
                {"OutSave_ns4_M1_nq1_warm", 4, 1, 1, 59, 2, 7, 8, LD_PAD, false, true, false, false, false, true, 0},
                {"OutSave_ns5_M1_nq3_warm_edge", 5, 3, 1, 59, 0, 10, 9, LD_PAD, false, true, false, false, false, true, 1},
                {"OutSave_ns2_M2_nq1_nowarm", 2, 1, 2, 56, 0, 2, 6, E, false, true, false, false, false, false, 0},
                {"OutSave_ns3_M3_nq3_nowarm", 3, 3, 3, 59, 1, 4, 7, LD_PAD, false, true, false, false, false, false, 0},
                {"OutSave_ns4_M5_nq1_nowarm", 4, 1, 5, 56, 2, 6, 8, E, false, true, false, false, false, false, 0},
                {"OutSave_ns5_M6_nq3_nowarm", 5, 3, 6, 59, 0, 8, 9, LD_PAD, false, true, false, false, false, false, 1},
                {"OutSave_ns2_M7_nq1_nowarm", 2, 1, 7, 56, 1, 1, 6, E, false, true, false, false, false, false, 0},
                {"OutSave_ns3_M8_nq3_nowarm", 3, 3, 8, 56, 0, 9, 7, E, false, true, false, false, false, false, 0},
                // Family 3: MixNormSaveNoPrivK<2..5, false/true> covering M=1..8, y/yl/yp/out/w=null + subnormal output
                {"NormSave_ns2_M1_nq1_y_yp_warm", 2, 1, 1, 56, 0, 2, 6, E, true, false, true, true, true, true, 0},
                {"NormSave_ns2_M1_subnormal_out", 2, 1, 1, 56, 0, 2, 7, E, true, true, true, true, true, false, 2},
                {"NormSave_ns3_M1_nq3_y_yp_warm", 3, 3, 1, 59, 1, 4, 7, LD_PAD, true, false, true, true, true, true, 0},
                {"NormSave_ns4_M1_nq1_out_y_warm", 4, 1, 1, 56, 2, 6, 8, E, true, true, true, false, false, true, 0},
                {"NormSave_ns5_M1_nq3_now_edge", 5, 3, 1, 59, 0, 8, 9, LD_PAD, true, false, false, true, true, true, 1},
                {"NormSave_ns2_M4_nq1_nowarm", 2, 1, 4, 56, 0, 3, 6, E, true, false, true, true, false, false, 0},
                {"NormSave_ns3_M6_nq3_nowarm", 3, 3, 6, 59, 1, 5, 7, LD_PAD, true, true, true, true, false, false, 0},
                {"NormSave_ns4_M7_nq1_nowarm", 4, 1, 7, 56, 2, 7, 8, E, true, false, false, true, false, false, 0},
                {"NormSave_ns5_M8_nq3_nowarm_edge", 5, 3, 8, 56, 0, 9, 9, LD_PAD, true, false, true, true, false, false, 1},
            };

            for (const auto &cs : cases) {
                // Pre-populate block table slots 0..5 with deterministic valid tinv/tsc on both ref and cand (and CPU)!
                std::vector<float> h_ti_init = make_poison_f(tinv_elems, POISON_REF_U32);
                std::vector<float> h_ts_init = make_poison_f(tsc_elems, POISON_REF_U32);
                for (int sl = 0; sl < 6; ++sl) {
                    mixsnp::SaveSpec seed{};
                    seed.ns = 1;
                    seed.nq = 0;
                    seed.t0 = 0;
                    seed.ntok = T_CAP;
                    seed.n = E;
                    seed.T = T_CAP;
                    seed.NQA = cs.nqa;
                    seed.slot_cap = SLOT_CAP;
                    seed.mk_slot = sl;
                    seed.ld = cs.ld;
                    seed.st[0] = h_st.data() + static_cast<size_t>(sl) * st_slot_elems;
                    seed.tinv = h_ti_init.data() + GUARD;
                    seed.tsc = h_ts_init.data() + GUARD;
                    seed.qall = h_qall_host_cpu.data();
                    for (int t0s = 0; t0s < T_CAP; t0s += 8) {
                        seed.t0 = t0s;
                        seed.ntok = std::min(8, T_CAP - t0s);
                        mixsnp::host::eval_incumbent_ref(mixsnp::SavePlan::make(seed));
                    }
                }
                // Copy initialized table to both ref & cand; overwrite ALL unused/target rows with distinct ref/cand poisons!
                std::vector<float> h_ti_ref_in = h_ti_init;
                std::vector<float> h_ti_cand_in = h_ti_init;
                std::vector<float> h_ts_ref_in = h_ts_init;
                std::vector<float> h_ts_cand_in = h_ts_init;
                // Give inactive slots 6..SLOT_CAP-1 distinct ref/cand poisons too!
                for (size_t i = 6u * T_CAP; i < tinv_elems; ++i) {
                    h_ti_ref_in[GUARD + i] = u32_f(POISON_REF_U32);
                    h_ti_cand_in[GUARD + i] = u32_f(POISON_CAND_U32);
                }
                for (size_t i = 6u * T_CAP * static_cast<size_t>(cs.nqa); i < tsc_elems; ++i) {
                    h_ts_ref_in[GUARD + i] = u32_f(POISON_REF_U32);
                    h_ts_cand_in[GUARD + i] = u32_f(POISON_CAND_U32);
                }
                for (int t = 0; t < cs.ntok; ++t) {
                    const size_t row = static_cast<size_t>(cs.mk) * T_CAP + static_cast<size_t>(cs.t0 + t);
                    h_ti_ref_in[GUARD + row] = u32_f(POISON_REF_U32);
                    h_ti_cand_in[GUARD + row] = u32_f(POISON_CAND_U32);
                    for (int q = 0; q < cs.nqa; ++q) {
                        const size_t idx = GUARD + row * static_cast<size_t>(cs.nqa) + static_cast<size_t>(q);
                        h_ts_ref_in[idx] = u32_f(POISON_REF_U32);
                        h_ts_cand_in[idx] = u32_f(POISON_CAND_U32);
                    }
                }

                upload_chunked(d.q, d_tinv_ref.data(), h_ti_ref_in.data(), h_ti_ref_in.size(), &skip_free);
                upload_chunked(d.q, d_tinv_cand.data(), h_ti_cand_in.data(), h_ti_cand_in.size(), &skip_free);
                upload_chunked(d.q, d_tsc_ref.data(), h_ts_ref_in.data(), h_ts_ref_in.size(), &skip_free);
                upload_chunked(d.q, d_tsc_cand.data(), h_ts_cand_in.data(), h_ts_cand_in.size(), &skip_free);

                auto p_out_ref = make_poison_f(out_elems, POISON_REF_U32);
                auto p_out_cand = make_poison_f(out_elems, POISON_CAND_U32);
                auto p_y_ref = make_poison_f(out_elems, POISON_REF_U32);
                auto p_y_cand = make_poison_f(out_elems, POISON_CAND_U32);
                auto p_yl_ref = make_poison_f(yl_elems, POISON_REF_U32);
                auto p_yl_cand = make_poison_f(yl_elems, POISON_CAND_U32);
                auto p_yp_ref = make_poison_u16(yp_elems, POISON_REF_U16);
                auto p_yp_cand = make_poison_u16(yp_elems, POISON_CAND_U16);
                upload_chunked(d.q, d_out_ref.data(), p_out_ref.data(), p_out_ref.size(), &skip_free);
                upload_chunked(d.q, d_out_cand.data(), p_out_cand.data(), p_out_cand.size(), &skip_free);
                upload_chunked(d.q, d_y_ref.data(), p_y_ref.data(), p_y_ref.size(), &skip_free);
                upload_chunked(d.q, d_y_cand.data(), p_y_cand.data(), p_y_cand.size(), &skip_free);
                upload_chunked(d.q, d_yl_ref.data(), p_yl_ref.data(), p_yl_ref.size(), &skip_free);
                upload_chunked(d.q, d_yl_cand.data(), p_yl_cand.data(), p_yl_cand.size(), &skip_free);
                upload_chunked(d.q, d_yp_ref.data(), p_yp_ref.data(), p_yp_ref.size(), &skip_free);
                upload_chunked(d.q, d_yp_cand.data(), p_yp_cand.data(), p_yp_cand.size(), &skip_free);

                const uint32_t zero_u32 = 0u;
                upload_chunked(d.q, d_sink_ref.data(), &zero_u32, 1u, &skip_free);
                upload_chunked(d.q, d_sink_cand.data(), &zero_u32, 1u, &skip_free);

                auto build_mixf = [&](float *tinv_p, float *tsc_p) {
                    fz::MixF a{};
                    a.ns = cs.ns;
                    for (int s = 0; s < cs.ns; ++s) {
                        const int src_slot = (cs.edge_mode == 2) ? 5
                                           : (cs.edge_mode == 1 && s == cs.ns - 1) ? 4
                                           : s;
                        a.st[s] = d_st.data() + static_cast<size_t>(src_slot) * st_slot_elems;
                        if (s + 1 < cs.ns) a.slot[s] = src_slot;
                    }
                    a.query = (cs.nq > 0) ? (d_q.data() + static_cast<size_t>(cs.qi0) * E) : nullptr;
                    a.nq = cs.nq;
                    a.qi0 = cs.qi0;
                    a.tinv = tinv_p;
                    a.tsc = tsc_p;
                    a.T = T_CAP;
                    a.NQA = cs.nqa;
                    a.t0 = cs.t0;
                    a.mk_slot = cs.mk;
                    a.qall = d_qall.data();
                    return a;
                };
                auto build_norm = [&](float *yp_b, float *ylp_b, uint16_t *ypp_b) {
                    fz::NormOut no{};
                    for (int j = 0; j < cs.nq; ++j) {
                        no.y[j] = yp_b + static_cast<size_t>(j) * 8u * E;
                        no.w[j] = cs.use_w ? (d_w.data() + static_cast<size_t>(j) * E) : nullptr;
                        no.yl[j] = cs.use_yl ? (ylp_b + static_cast<size_t>(j) * yl_stride) : nullptr;
                        no.yp[j] = cs.use_yp ? (ypp_b + static_cast<size_t>(j) * yp_stride) : nullptr;
                    }
                    return no;
                };
                auto build_warm = [&](uint32_t *sink_p) {
                    fz::Warm wm{};
                    if (cs.warm) {
                        wm.nwg = 2;
                        wm.sink = sink_p;
                        wm.s.k = 1;
                        wm.s.p[0] = reinterpret_cast<const uint8_t *>(d_warm.data());
                        wm.s.n[0] = warm_words * sizeof(uint32_t);
                    }
                    return wm;
                };

                const fz::MixF a_ref = build_mixf(d_tinv_ref.data() + GUARD, d_tsc_ref.data() + GUARD);
                const fz::MixF a_cand = build_mixf(d_tinv_cand.data() + GUARD, d_tsc_cand.data() + GUARD);
                const fz::NormOut no_ref = build_norm(d_y_ref.data() + GUARD, d_yl_ref.data() + GUARD, d_yp_ref.data() + GUARD);
                const fz::NormOut no_cand = build_norm(d_y_cand.data() + GUARD, d_yl_cand.data() + GUARD, d_yp_cand.data() + GUARD);
                const fz::Warm wm_ref = build_warm(d_sink_ref.data());
                const fz::Warm wm_cand = build_warm(d_sink_cand.data());
                float *out_r = cs.use_out ? (d_out_ref.data() + GUARD) : nullptr;
                float *out_c = cs.use_out ? (d_out_cand.data() + GUARD) : nullptr;

                mixsnp::SaveRoute route{};
                {
                    QueueDrainGuard drain{d.q, &skip_free};
                    fz::mix_fused(d.q, a_ref, cs.ld, out_r, cs.norm ? &no_ref : nullptr, 1e-6f, E, cs.ntok, wm_ref, 1);
                    mixsnp::mix_save_nopriv<>(d.q, a_cand, SLOT_CAP, cs.ld, out_c, cs.norm ? &no_cand : nullptr, 1e-6f, E,
                                              cs.ntok, wm_cand, 1, h_qall_dev.data(), h_qall_dev.size(), h_qext.data(), &route);
                    wait_checked(d.q, &skip_free);
                }

                // Download ALL outputs + ALL saved table words + warm sink
                std::vector<float> h_ti_r(h_ti_ref_in.size()), h_ti_c(h_ti_cand_in.size());
                std::vector<float> h_ts_r(h_ts_ref_in.size()), h_ts_c(h_ts_cand_in.size());
                std::vector<float> h_out_r(p_out_ref.size()), h_out_c(p_out_cand.size());
                std::vector<float> h_y_r(p_y_ref.size()), h_y_c(p_y_cand.size());
                std::vector<float> h_yl_r(p_yl_ref.size()), h_yl_c(p_yl_cand.size());
                std::vector<uint16_t> h_yp_r(p_yp_ref.size()), h_yp_c(p_yp_cand.size());
                uint32_t sink_r = 0u, sink_c = 0u;

                download_sync(d.q, h_ti_r.data(), d_tinv_ref.data(), h_ti_r.size(), &skip_free);
                download_sync(d.q, h_ti_c.data(), d_tinv_cand.data(), h_ti_c.size(), &skip_free);
                download_sync(d.q, h_ts_r.data(), d_tsc_ref.data(), h_ts_r.size(), &skip_free);
                download_sync(d.q, h_ts_c.data(), d_tsc_cand.data(), h_ts_c.size(), &skip_free);
                download_sync(d.q, h_out_r.data(), d_out_ref.data(), h_out_r.size(), &skip_free);
                download_sync(d.q, h_out_c.data(), d_out_cand.data(), h_out_c.size(), &skip_free);
                download_sync(d.q, h_y_r.data(), d_y_ref.data(), h_y_r.size(), &skip_free);
                download_sync(d.q, h_y_c.data(), d_y_cand.data(), h_y_c.size(), &skip_free);
                download_sync(d.q, h_yl_r.data(), d_yl_ref.data(), h_yl_r.size(), &skip_free);
                download_sync(d.q, h_yl_c.data(), d_yl_cand.data(), h_yl_c.size(), &skip_free);
                download_sync(d.q, h_yp_r.data(), d_yp_ref.data(), h_yp_r.size(), &skip_free);
                download_sync(d.q, h_yp_c.data(), d_yp_cand.data(), h_yp_c.size(), &skip_free);
                download_sync(d.q, &sink_r, d_sink_ref.data(), 1u, &skip_free);
                download_sync(d.q, &sink_c, d_sink_cand.data(), 1u, &skip_free);

                // Also run CPU reference on identical inputs to verify GPU == CPU (report-only for exp/sqrt ULP, exact for tinv/tsc/out)
                std::vector<float> cpu_ti = h_ti_init;
                std::vector<float> cpu_ts = h_ts_init;
                std::vector<float> cpu_out = make_poison_f(out_elems, POISON_REF_U32);
                std::vector<float> cpu_y = make_poison_f(out_elems, POISON_REF_U32);
                std::vector<float> cpu_yl = make_poison_f(yl_elems, POISON_REF_U32);
                std::vector<uint16_t> cpu_yp = make_poison_u16(yp_elems, POISON_REF_U16);
                uint32_t cpu_sink = 0u;
                {
                    mixsnp::SaveSpec s_cpu{};
                    s_cpu.ns = cs.ns;
                    s_cpu.nq = cs.nq;
                    s_cpu.qi0 = cs.qi0;
                    s_cpu.t0 = cs.t0;
                    s_cpu.ntok = cs.ntok;
                    s_cpu.n = E;
                    s_cpu.T = T_CAP;
                    s_cpu.NQA = cs.nqa;
                    s_cpu.slot_cap = SLOT_CAP;
                    s_cpu.mk_slot = cs.mk;
                    s_cpu.ld = cs.ld;
                    s_cpu.norm = cs.norm;
                    s_cpu.eps = 1e-6f;
                    for (int s = 0; s < cs.ns; ++s) {
                        const int src_slot = (cs.edge_mode == 2) ? 5
                                           : (cs.edge_mode == 1 && s == cs.ns - 1) ? 4
                                           : s;
                        s_cpu.st[s] = h_st.data() + static_cast<size_t>(src_slot) * st_slot_elems;
                        if (s + 1 < cs.ns) s_cpu.slot[s] = src_slot;
                    }
                    s_cpu.query = (cs.nq > 0) ? (h_q.data() + static_cast<size_t>(cs.qi0) * E) : nullptr;
                    s_cpu.tinv = cpu_ti.data() + GUARD;
                    s_cpu.tsc = cpu_ts.data() + GUARD;
                    s_cpu.qall = h_qall_host_cpu.data();
                    s_cpu.qall_host = h_qall_host_cpu.data();
                    s_cpu.qall_host_count = h_qall_host_cpu.size();
                    s_cpu.qall_ext = h_qext.data();
                    s_cpu.out = cs.use_out ? (cpu_out.data() + GUARD) : nullptr;
                    if (cs.norm) {
                        for (int j = 0; j < cs.nq; ++j) {
                            s_cpu.y[j] = cpu_y.data() + GUARD + static_cast<size_t>(j) * 8u * E;
                            s_cpu.w[j] = cs.use_w ? (h_w.data() + static_cast<size_t>(j) * E) : nullptr;
                            s_cpu.yl[j] = cs.use_yl ? (cpu_yl.data() + GUARD + static_cast<size_t>(j) * yl_stride) : nullptr;
                            s_cpu.yp[j] = cs.use_yp ? (cpu_yp.data() + GUARD + static_cast<size_t>(j) * yp_stride) : nullptr;
                        }
                    }
                    if (cs.warm) {
                        s_cpu.nW = 2;
                        s_cpu.sink = &cpu_sink;
                        s_cpu.wk = 1;
                        s_cpu.wp[0] = reinterpret_cast<const uint8_t *>(h_warm.data());
                        s_cpu.wn[0] = warm_words * sizeof(uint32_t);
                    }
                    mixsnp::host::eval_incumbent_ref(mixsnp::SavePlan::make(s_cpu));
                }

                // Compare active written regions bit-for-bit (GPU cand == GPU ref) + verify untouched regions against own snapshots!
                bool ok = route.live && (sink_r == sink_c) && (!cs.warm || sink_c == WARM_TRIG_U32);
                size_t mm_ti = 0, mm_ts = 0, mm_out = 0, mm_y = 0, mm_yl = 0, mm_yp = 0, mm_cpu_ti = 0, mm_cpu_ts = 0;

                // 1. tinv & tsc: active mk_slot rows MUST equal GPU ref AND CPU ref; EVERY inactive row/guard MUST equal its own initial snapshot!
                for (size_t i = 0; i < GUARD; ++i) {
                    const size_t t_ti = h_ti_r.size() - GUARD + i;
                    const size_t t_ts = h_ts_r.size() - GUARD + i;
                    if (f_u32(h_ti_r[i]) != POISON_GUARD_U32 || f_u32(h_ti_c[i]) != POISON_GUARD_U32 ||
                        f_u32(h_ti_r[t_ti]) != POISON_GUARD_U32 || f_u32(h_ti_c[t_ti]) != POISON_GUARD_U32) ++mm_ti;
                    if (f_u32(h_ts_r[i]) != POISON_GUARD_U32 || f_u32(h_ts_c[i]) != POISON_GUARD_U32 ||
                        f_u32(h_ts_r[t_ts]) != POISON_GUARD_U32 || f_u32(h_ts_c[t_ts]) != POISON_GUARD_U32) ++mm_ts;
                }
                for (size_t row = 0; row < tinv_elems; ++row) {
                    const int sl = static_cast<int>(row / T_CAP);
                    const int at = static_cast<int>(row % T_CAP);
                    const bool active_row = (sl == cs.mk && at >= cs.t0 && at < cs.t0 + cs.ntok);
                    if (active_row) {
                        if (f_u32(h_ti_r[GUARD + row]) != f_u32(h_ti_c[GUARD + row])) ++mm_ti;
                        if (f_u32(h_ti_c[GUARD + row]) != f_u32(cpu_ti[GUARD + row])) ++mm_cpu_ti;
                    } else {
                        if (f_u32(h_ti_r[GUARD + row]) != f_u32(h_ti_ref_in[GUARD + row]) ||
                            f_u32(h_ti_c[GUARD + row]) != f_u32(h_ti_cand_in[GUARD + row])) ++mm_ti;
                    }
                }
                const size_t nqa_u = static_cast<size_t>(cs.nqa);
                for (size_t idx = 0; idx < tsc_elems; ++idx) {
                    const size_t row = idx / nqa_u;
                    const int sl = static_cast<int>(row / T_CAP);
                    const int at = static_cast<int>(row % T_CAP);
                    const bool active_el = (row < tinv_elems && sl == cs.mk && at >= cs.t0 && at < cs.t0 + cs.ntok);
                    if (active_el) {
                        if (f_u32(h_ts_r[GUARD + idx]) != f_u32(h_ts_c[GUARD + idx])) ++mm_ts;
                        if (f_u32(h_ts_c[GUARD + idx]) != f_u32(cpu_ts[GUARD + idx])) ++mm_cpu_ts;
                    } else {
                        if (f_u32(h_ts_r[GUARD + idx]) != f_u32(h_ts_ref_in[GUARD + idx]) ||
                            f_u32(h_ts_c[GUARD + idx]) != f_u32(h_ts_cand_in[GUARD + idx])) ++mm_ts;
                    }
                }
                if (mm_ti != 0 || mm_ts != 0 || mm_cpu_ti != 0 || mm_cpu_ts != 0) {
                    std::printf("    Table mismatch: gpu(tinv=%zu tsc=%zu) cpu(tinv=%zu tsc=%zu)\n",
                                mm_ti, mm_ts, mm_cpu_ti, mm_cpu_ts);
                    ok = false;
                }

                // 2. out / y: check active written elements bit-for-bit AND untouched elements retain their own poison!
                auto verify_buf = [&](const std::vector<float> &vr, const std::vector<float> &vc, size_t n_written_j,
                                      size_t j_stride, bool written, const char *lbl, size_t &mm) {
                    mm = 0;
                    for (size_t i = 0; i < GUARD; ++i) {
                        if (f_u32(vr[i]) != POISON_GUARD_U32 || f_u32(vc[i]) != POISON_GUARD_U32 ||
                            f_u32(vr[vr.size() - GUARD + i]) != POISON_GUARD_U32 ||
                            f_u32(vc[vc.size() - GUARD + i]) != POISON_GUARD_U32) {
                            ++mm;
                        }
                    }
                    const size_t inner = vr.size() - 2u * GUARD;
                    for (size_t idx = 0; idx < inner; ++idx) {
                        bool is_live = false;
                        if (written && cs.nq > 0) {
                            const size_t j = idx / j_stride;
                            const size_t rem = idx % j_stride;
                            if (j < static_cast<size_t>(cs.nq) && rem < n_written_j) is_live = true;
                        }
                        if (is_live) {
                            if (f_u32(vr[GUARD + idx]) != f_u32(vc[GUARD + idx])) ++mm;
                        } else {
                            if (f_u32(vr[GUARD + idx]) != POISON_REF_U32 || f_u32(vc[GUARD + idx]) != POISON_CAND_U32) {
                                ++mm;
                            }
                        }
                    }
                    if (mm != 0) std::printf("    MISMATCH %s: %zu\n", lbl, mm);
                    return mm == 0;
                };

                ok &= verify_buf(h_out_r, h_out_c, static_cast<size_t>(cs.ntok) * E, static_cast<size_t>(cs.ntok) * E,
                                 cs.use_out, "out", mm_out);
                ok &= verify_buf(h_y_r, h_y_c, static_cast<size_t>(cs.ntok) * E, 8u * E, cs.norm, "y", mm_y);

                // 3. yl (xlane layout): compare mapped xlane_at(0..E-1) bit-for-bit, and check EVERY unwritten padding hole against its OWN poison!
                {
                    mm_yl = 0;
                    for (size_t i = 0; i < GUARD; ++i) {
                        if (f_u32(h_yl_r[i]) != POISON_GUARD_U32 || f_u32(h_yl_c[i]) != POISON_GUARD_U32 ||
                            f_u32(h_yl_r[h_yl_r.size() - GUARD + i]) != POISON_GUARD_U32 ||
                            f_u32(h_yl_c[h_yl_c.size() - GUARD + i]) != POISON_GUARD_U32) {
                            ++mm_yl;
                        }
                    }
                    const size_t inner = h_yl_r.size() - 2u * GUARD;
                    for (size_t idx = 0; idx < inner; ++idx) {
                        const size_t j = idx / yl_stride;
                        const size_t rem = idx % yl_stride;
                        const size_t t = rem / xlf;
                        const size_t col = rem % xlf;
                        const bool is_live = cs.norm && cs.use_yl && j < static_cast<size_t>(cs.nq) &&
                                             t < static_cast<size_t>(cs.ntok) && yl_live_col[col] != 0u;
                        if (is_live) {
                            if (f_u32(h_yl_r[GUARD + idx]) != f_u32(h_yl_c[GUARD + idx])) ++mm_yl;
                        } else {
                            if (f_u32(h_yl_r[GUARD + idx]) != POISON_REF_U32 ||
                                f_u32(h_yl_c[GUARD + idx]) != POISON_CAND_U32) {
                                ++mm_yl;
                            }
                        }
                    }
                    if (mm_yl != 0) {
                        std::printf("    MISMATCH yl: %zu\n", mm_yl);
                        ok = false;
                    }
                }

                // 4. yp (uint16_t)
                {
                    mm_yp = 0;
                    for (size_t i = 0; i < GUARD; ++i) {
                        if (h_yp_r[i] != POISON_GUARD_U16 || h_yp_c[i] != POISON_GUARD_U16 ||
                            h_yp_r[h_yp_r.size() - GUARD + i] != POISON_GUARD_U16 ||
                            h_yp_c[h_yp_c.size() - GUARD + i] != POISON_GUARD_U16) {
                            ++mm_yp;
                        }
                    }
                    const size_t inner = h_yp_r.size() - 2u * GUARD;
                    for (size_t idx = 0; idx < inner; ++idx) {
                        const bool is_live = cs.norm && cs.use_yp && (idx < static_cast<size_t>(cs.nq) * yp_stride);
                        if (is_live) {
                            if (h_yp_r[GUARD + idx] != h_yp_c[GUARD + idx]) ++mm_yp;
                        } else {
                            if (h_yp_r[GUARD + idx] != POISON_REF_U16 || h_yp_c[GUARD + idx] != POISON_CAND_U16) ++mm_yp;
                        }
                    }
                    if (mm_yp != 0) {
                        std::printf("    MISMATCH yp: %zu\n", mm_yp);
                        ok = false;
                    }
                }

                // Ordered CPU-vs-GPU ULP diagnostic + separate signed-zero diff count + subnormal output assertion!
                uint32_t max_cpu_ulp = 0u;
                size_t sign_zero_diffs = 0u;
                size_t subnormal_cnt = 0u;
                if (cs.use_out || cs.norm) {
                    const auto &g_vec = cs.norm ? h_y_c : h_out_c;
                    const auto &c_vec = cs.norm ? cpu_y : cpu_out;
                    const size_t j_stride = cs.norm ? (8u * E) : (static_cast<size_t>(cs.ntok) * E);
                    for (int j = 0; j < cs.nq; ++j) {
                        for (size_t i = 0; i < static_cast<size_t>(cs.ntok) * E; ++i) {
                            const size_t idx = GUARD + static_cast<size_t>(j) * j_stride + i;
                            const float gf = g_vec[idx], cf = c_vec[idx];
                            if (is_f32_subnormal(gf)) ++subnormal_cnt;
                            const uint32_t ga = f_u32(gf), cb = f_u32(cf);
                            if (ga != cb) {
                                if (gf == 0.0f && cf == 0.0f) {
                                    ++sign_zero_diffs;
                                } else if (!std::isnan(gf) && !std::isnan(cf)) {
                                    const uint32_t oa = ordered_f32_u32(gf), ob = ordered_f32_u32(cf);
                                    const uint32_t d_u = (oa > ob) ? (oa - ob) : (ob - oa);
                                    max_cpu_ulp = std::max(max_cpu_ulp, d_u);
                                }
                            }
                        }
                    }
                    if (cs.edge_mode == 2 && subnormal_cnt == 0u) {
                        std::printf("    FAIL subnormal fixture produced 0 FP_SUBNORMAL output words!\n");
                        ok = false;
                    }
                }

                if (ok) {
                    ++pass;
                    std::printf("  PASS %-34s 0-ULP GPU==Ref (tinv/tsc/out/y/yl/yp/warm) cpu_ulp=%u sz_diff=%zu%s\n",
                                cs.name, max_cpu_ulp, sign_zero_diffs,
                                (cs.edge_mode == 2) ? " [FP_SUBNORMAL verified]" : "");
                } else {
                    ++fail;
                    std::printf("  FAIL %-34s route=%d sink=%08x/%08x\n", cs.name, route.live ? 1 : 0, sink_r, sink_c);
                }
            }

            // Stage 2B: Candidate-only two-writer (gid=0 & gid=1) atomic_ref warm-sink check across all 3 kernel families
            {
                auto test_cand_2writer = [&](mixsnp::SaveKind kind, const char *label) {
                    const uint32_t z0 = 0u;
                    upload_chunked(d.q, d_sink_cand.data(), &z0, 1u, &skip_free);
                    fz::MixF a{};
                    a.ns = (kind == mixsnp::SaveKind::SAVE_ONLY) ? 1 : 2;
                    a.st[0] = d_st.data();
                    if (a.ns == 2) {
                        a.st[1] = d_st.data() + st_slot_elems;
                        a.slot[0] = 0;
                    }
                    a.query = (kind == mixsnp::SaveKind::SAVE_ONLY) ? nullptr : d_q.data();
                    a.nq = (kind == mixsnp::SaveKind::SAVE_ONLY) ? 0 : 1;
                    a.qi0 = 0;
                    a.tinv = d_tinv_cand.data() + GUARD;
                    a.tsc = d_tsc_cand.data() + GUARD;
                    a.T = T_CAP;
                    a.NQA = 56;
                    a.t0 = 0;
                    a.mk_slot = 6;
                    a.qall = d_qall.data();

                    fz::NormOut no{};
                    no.y[0] = d_y_cand.data() + GUARD;
                    no.w[0] = d_w.data();
                    float *out_p = (kind == mixsnp::SaveKind::OUT_SAVE) ? (d_out_cand.data() + GUARD) : nullptr;
                    const fz::NormOut *nop = (kind == mixsnp::SaveKind::NORM_SAVE) ? &no : nullptr;

                    fz::Warm wm{};
                    wm.nwg = 2;
                    wm.sink = d_sink_cand.data();
                    wm.s.k = 1;
                    wm.s.p[0] = reinterpret_cast<const uint8_t *>(d_warm2.data());
                    wm.s.n[0] = warm_words * sizeof(uint32_t);

                    mixsnp::SaveRoute r{};
                    {
                        QueueDrainGuard drain{d.q, &skip_free};
                        mixsnp::mix_save_nopriv<>(d.q, a, SLOT_CAP, E, out_p, nop, 1e-6f, E, 1, wm, 1,
                                                  h_qall_dev.data(), h_qall_dev.size(), h_qext.data(), &r);
                        wait_checked(d.q, &skip_free);
                    }
                    uint32_t sink_v = 0u;
                    download_sync(d.q, &sink_v, d_sink_cand.data(), 1u, &skip_free);
                    if (r.live && sink_v == WARM_TRIG_U32) {
                        ++pass;
                        std::printf("  PASS %-34s atomic_ref 2-writer sink=%08x\n", label, sink_v);
                    } else {
                        ++fail;
                        std::printf("  FAIL %-34s live=%d sink=%08x\n", label, r.live ? 1 : 0, sink_v);
                    }
                };
                test_cand_2writer(mixsnp::SaveKind::SAVE_ONLY, "cand_only_2writer_SaveOnly");
                test_cand_2writer(mixsnp::SaveKind::OUT_SAVE, "cand_only_2writer_OutSave");
                test_cand_2writer(mixsnp::SaveKind::NORM_SAVE, "cand_only_2writer_NormSave");
            }

            // Stage 2C: Verify drop-in mix_save_nopriv fallback (mk_slot=-1) & fail-closed throw (does NOT touch GPU buffers!)
            {
                fz::MixF a_bad{};
                a_bad.ns = 2;
                a_bad.st[0] = d_st.data();
                a_bad.st[1] = d_st.data() + st_slot_elems;
                a_bad.slot[0] = 0;
                a_bad.query = d_q.data();
                a_bad.nq = 1;
                a_bad.qi0 = 0;
                a_bad.tinv = d_tinv_cand.data() + GUARD;
                a_bad.tsc = d_tsc_cand.data() + GUARD;
                a_bad.T = T_CAP;
                a_bad.NQA = 56;
                a_bad.mk_slot = 0; // MALFORMED: overlaps live slot 0!
                a_bad.qall = d_qall.data();

                bool threw = false;
                mixsnp::SaveRoute r{};
                try {
                    (void)mixsnp::mix_save_nopriv<>(d.q, a_bad, SLOT_CAP, E, d_out_cand.data() + GUARD, nullptr, 1e-6f, E,
                                                    1, fz::Warm{}, 1, h_qall_dev.data(), h_qall_dev.size(), h_qext.data(), &r);
                } catch (const std::runtime_error &) {
                    threw = true;
                }
                if (threw && r.route == mixsnp::SaveRouteKind::MALFORMED) {
                    ++pass;
                    std::printf("  PASS dropin_malformed_throws_no_launch\n");
                } else {
                    ++fail;
                    std::printf("  FAIL dropin_malformed_throws_no_launch threw=%d route=%d\n", threw ? 1 : 0,
                                static_cast<int>(r.route));
                }

                // Fallback case: mk_slot = -1 must route FALLBACK and match fz::mix_fused 0-ULP
                a_bad.mk_slot = -1;
                fz::MixF a_fb_ref = a_bad;
                a_fb_ref.tinv = d_tinv_ref.data() + GUARD;
                a_fb_ref.tsc = d_tsc_ref.data() + GUARD;
                auto p_out_r = make_poison_f(out_elems, POISON_REF_U32);
                auto p_out_c = make_poison_f(out_elems, POISON_CAND_U32);
                upload_chunked(d.q, d_out_ref.data(), p_out_r.data(), p_out_r.size(), &skip_free);
                upload_chunked(d.q, d_out_cand.data(), p_out_c.data(), p_out_c.size(), &skip_free);
                mixsnp::SaveRoute r_fb{};
                {
                    QueueDrainGuard drain{d.q, &skip_free};
                    fz::mix_fused(d.q, a_fb_ref, E, d_out_ref.data() + GUARD, nullptr, 1e-6f, E, 1, fz::Warm{}, 1);
                    mixsnp::mix_save_nopriv<>(d.q, a_bad, SLOT_CAP, E, d_out_cand.data() + GUARD, nullptr, 1e-6f, E, 1,
                                              fz::Warm{}, 1, h_qall_dev.data(), h_qall_dev.size(), h_qext.data(), &r_fb);
                    wait_checked(d.q, &skip_free);
                }
                download_sync(d.q, p_out_r.data(), d_out_ref.data(), p_out_r.size(), &skip_free);
                download_sync(d.q, p_out_c.data(), d_out_cand.data(), p_out_c.size(), &skip_free);
                bool fb_ok = (r_fb.route == mixsnp::SaveRouteKind::FALLBACK && !r_fb.live);
                for (size_t i = 0; i < static_cast<size_t>(E); ++i) {
                    if (f_u32(p_out_r[GUARD + i]) != f_u32(p_out_c[GUARD + i])) fb_ok = false;
                }
                if (fb_ok) {
                    ++pass;
                    std::printf("  PASS dropin_fallback_mk_neg1_0ULP\n");
                } else {
                    ++fail;
                    std::printf("  FAIL dropin_fallback_mk_neg1_0ULP\n");
                }
            }

            wait_checked(d.q, &skip_free);
        } // <-- ALL DevBufs & QueueDrainGuards destroyed and drained BEFORE skip_free check!

        if (skip_free) return 1;
        std::printf("\ntest_mix_save_nopriv [%s]: %d PASS, %d FAIL\n", fma_tag, pass, fail);
        return fail == 0 ? 0 : 1;
    } catch (const std::exception &e) {
        std::fprintf(stderr, "FATAL: %s\n", e.what());
        return 1;
    }
}
