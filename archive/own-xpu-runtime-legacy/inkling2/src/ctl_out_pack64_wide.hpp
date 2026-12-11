#pragma once
// ctl_out_pack64_wide.hpp: Production wide (M = 1..32, targeting M = 9..32) coalesced PACK16 loop-control
// gain|forget output kernel (2304 x 64, certified K_F32H, NM in {1, 3}) for ink_run_multi (Win #40).
//
// Instantiates ONLY ONE production GPU kernel: Rows64WidePack16K<CtlOp> (PACK16_T1, grf_size<128>, 0 spills,
// 0 SLM, 0 barriers, 0 B extra VRAM reading the existing in-place PACK_OFFSET = 294,912 copy populated at load
// by ctl64::repack_ctl64_home).
//
// Exactness: 100% bit-for-bit identical to CtlRows<true>, ctl64::CTL64_PACK16, CtlOutR64, and CtlOutR643K in
// both FMA and -DINK_NO_FMA builds.
//
// Host-only mode: define INK_CTL64W_HOST_ONLY before including this header (and #undef it immediately after).
// Zero macros are defined by this header.

#include <array>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <type_traits>

#ifndef INK_CTL64W_HOST_ONLY
#include "ctl_out_pack64.hpp"
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif

namespace ink::ctl64w {

inline constexpr int ROWS = 2304;
inline constexpr int COLS = 64;
inline constexpr int NC = COLS / 32;                      // 2 chunks
inline constexpr int WORDS = COLS / 2;                    // 32 uint32 halfword pairs per row
inline constexpr int VL = 16;                             // SG16 = 16 consecutive rows per packed group
inline constexpr int MAX_MODS = 3;
inline constexpr int MAX_TOK = 32;
inline constexpr int WG_DEFAULT = 64;                     // 4 SGs = 64 rows per WG (divides 2304)
inline constexpr size_t HI16_BYTES = static_cast<size_t>(ROWS) * COLS * 2u;  // 294,912
inline constexpr size_t F32_BYTES = static_cast<size_t>(ROWS) * COLS * 4u;   // 589,824
inline constexpr size_t PACK_OFFSET = HI16_BYTES;                             // 294,912
inline constexpr size_t W_ALIGN = 64;
inline constexpr size_t X_ALIGN = 16;

static_assert(NC == 2 && WORDS == 32 && ROWS % VL == 0 && ROWS % WG_DEFAULT == 0 && PACK_OFFSET % W_ALIGN == 0,
              "ink::ctl64w geometry mismatch");

constexpr size_t pack_index(int r, int p) noexcept {
    return (static_cast<size_t>(r / VL) * WORDS + static_cast<size_t>(p)) * VL + static_cast<size_t>(r % VL);
}

// ---- shared scalar arithmetic helpers --------------------------------------------------------------------------

#ifdef INK_CTL64W_HOST_ONLY
[[gnu::noinline]] inline float add_f32(float a, float b) noexcept { return a + b; }
[[gnu::noinline]] inline float mul_f32(float a, float b) noexcept { return a * b; }
[[gnu::noinline]] inline float mac_f32(float acc, float a, float b) noexcept {
#ifdef INK_NO_FMA
    const float p = mul_f32(a, b);
    return add_f32(acc, p);
#else
    return std::fma(a, b, acc);
#endif
}
inline float f32_from_bits(uint32_t u) noexcept { return std::bit_cast<float>(u); }
inline float f32_even_from_pair(uint32_t w) noexcept { return f32_from_bits(w << 16); }
inline float f32_odd_from_pair(uint32_t w) noexcept { return f32_from_bits(w & 0xFFFF0000u); }
inline float tanh_f32(float x) noexcept { return std::tanh(x); }
#else
inline float add_f32(float a, float b) noexcept { return a + b; }
inline float mul_f32(float a, float b) noexcept { return a * b; }
inline float mac_f32(float acc, float a, float b) noexcept { return ink::mac(acc, a, b); }
inline float f32_even_from_pair(uint32_t w) noexcept { return ink::cert::f32_even_from_pair(w); }
inline float f32_odd_from_pair(uint32_t w) noexcept { return ink::cert::f32_odd_from_pair(w); }
inline float tanh_f32(float x) noexcept { return sycl::tanh(x); }
#endif

inline float reduce_2chunks(float c0, float c1) noexcept {
    return add_f32(add_f32(0.0f, c0), add_f32(0.0f, c1));
}

inline float accum_4words(float sm, uint32_t w0, uint32_t w1, uint32_t w2, uint32_t w3,
                          const float *x8) noexcept {
    sm = mac_f32(sm, f32_even_from_pair(w0), x8[0]);
    sm = mac_f32(sm, f32_odd_from_pair(w0),  x8[1]);
    sm = mac_f32(sm, f32_even_from_pair(w1), x8[2]);
    sm = mac_f32(sm, f32_odd_from_pair(w1),  x8[3]);
    sm = mac_f32(sm, f32_even_from_pair(w2), x8[4]);
    sm = mac_f32(sm, f32_odd_from_pair(w2),  x8[5]);
    sm = mac_f32(sm, f32_even_from_pair(w3), x8[6]);
    sm = mac_f32(sm, f32_odd_from_pair(w3),  x8[7]);
    return sm;
}

// ---- jobs, op concepts, validation & immutable Plan ------------------------------------------------------------

struct DotOp {
    float *g = nullptr;
    float *f = nullptr;
    int n = ROWS;
    void operator()(int k, int i, float gv, float fv) const {
        const size_t j = static_cast<size_t>(k) * static_cast<size_t>(n) + static_cast<size_t>(i);
        g[j] = gv;
        f[j] = fv;
    }
};

#ifdef INK_CTL64W_HOST_ONLY
struct CtlOpHost {
    const float *cur = nullptr, *msg = nullptr;
    float *y = nullptr;
    int n = ROWS;
    void operator()(int k, int i, float gv, float fv) const {
        const size_t j = static_cast<size_t>(k) * static_cast<size_t>(n) + static_cast<size_t>(i);
        const float fo = tanh_f32(fv), ga = tanh_f32(gv);
        const float c = add_f32(mul_f32(fo, -1.0f), 1.0f);
        y[j] = add_f32(mul_f32(c, cur[j]), mul_f32(ga, msg[j]));
    }
};
#endif

template <class Op> concept CtlOpLike = requires(Op o) { o.cur; o.msg; o.y; o.n; };
template <class Op> concept DotOpLike = requires(Op o) { o.g; o.f; o.n; } && !CtlOpLike<Op>;

template <class Op> struct ModT {
    const uint8_t *g = nullptr;
    const uint8_t *f = nullptr;
    const float *x = nullptr;
    int ldx = 0;
    Op op{};
    // Explicit non-defaulted capacities + verified PACK16 second-half attestation:
    size_t g_bytes = 0;
    size_t f_bytes = 0;
    size_t x_floats = 0;
    size_t out_floats = 0;
    size_t cur_floats = 0;
    size_t msg_floats = 0;
    bool packed_verified = false;
};

template <class Op> struct JobsT {
    ModT<Op> m[MAX_MODS];
    int nm = 0;
    int nt = 1;
    int wg = WG_DEFAULT;
};

namespace detail {
struct Span { uintptr_t lo = 0, hi = 0; };
inline Span make_span(const void *p, size_t bytes, const char *what) {
    const uintptr_t lo = reinterpret_cast<uintptr_t>(p);
    if (bytes > std::numeric_limits<uintptr_t>::max() - lo)
        throw std::invalid_argument(std::string("ctl64w: ") + what + ": overflow");
    return {lo, lo + bytes};
}
inline bool overlap(Span a, Span b) noexcept { return a.lo < b.hi && b.lo < a.hi; }
inline bool aligned(const void *p, size_t a) noexcept { return p && (reinterpret_cast<uintptr_t>(p) % a) == 0; }
} // namespace detail

template <class Op> inline void validate(const JobsT<Op> &jb) {
    static_assert(CtlOpLike<Op> || DotOpLike<Op>, "ctl64w: unsupported Op");
    auto bad = [](const std::string &w) { throw std::invalid_argument("ctl64w: " + w); };
    if (jb.nm < 1 || jb.nm > MAX_MODS) bad("nm must be 1..3");
    if (jb.nt < 1 || jb.nt > MAX_TOK) bad("nt must be 1..32");
    if (jb.wg < VL || jb.wg > 1024 || jb.wg % VL || ROWS % jb.wg) bad("wg must divide 2304 and be a multiple of 16 <= 1024");
    detail::Span in[MAX_MODS * 5], out[MAX_MODS * 2];
    int nin = 0, nout = 0;
    const size_t vec_f = static_cast<size_t>(jb.nt) * ROWS;
    const size_t vec = vec_f * sizeof(float);
    for (int k = 0; k < jb.nm; ++k) {
        const ModT<Op> &m = jb.m[k];
        if (!m.g || !m.f || !m.x) bad("null g/f/x");
        if (!detail::aligned(m.g, W_ALIGN) || !detail::aligned(m.f, W_ALIGN)) bad("g/f not 64-byte aligned");
        if (!detail::aligned(m.x, X_ALIGN)) bad("x not 16-byte aligned");
        const int ldx = m.ldx;
        if (ldx < 0 || ldx > (1 << 26)) bad("ldx out of range");
        if (jb.nt > 1 && ldx != 0 && (ldx < COLS || ldx % 4)) bad("ldx must be 0 or mult of 4 >= 64");
        if (!m.packed_verified) bad("PACK16 second half not verified/repacked");
        if (m.g_bytes < F32_BYTES || m.f_bytes < F32_BYTES) bad("gain/forget slot capacity < 589,824 bytes");
        in[nin++] = detail::make_span(m.g, F32_BYTES, "gain slot");
        in[nin++] = detail::make_span(m.f, F32_BYTES, "forget slot");
        const size_t x_need_f = static_cast<size_t>(jb.nt - 1) * static_cast<size_t>(ldx) + COLS;
        if (m.x_floats < x_need_f) bad("x capacity too small");
        in[nin++] = detail::make_span(m.x, x_need_f * sizeof(float), "x");
        if (m.op.n != ROWS) bad("op.n must be 2304");
        if (m.out_floats < vec_f) bad("output capacity < nt * 2304 floats");
        if constexpr (CtlOpLike<Op>) {
            if (!m.op.cur || !m.op.msg || !m.op.y) bad("null cur/msg/y");
            if (!detail::aligned(m.op.cur, 4) || !detail::aligned(m.op.msg, 4) || !detail::aligned(m.op.y, 4)) bad("cur/msg/y misaligned");
            if (m.cur_floats < vec_f || m.msg_floats < vec_f) bad("cur/msg capacity < nt * 2304 floats");
            in[nin++] = detail::make_span(m.op.cur, vec, "cur");
            in[nin++] = detail::make_span(m.op.msg, vec, "msg");
            out[nout++] = detail::make_span(m.op.y, vec, "y");
        } else {
            if (!m.op.g || !m.op.f) bad("null g/f outputs");
            if (!detail::aligned(m.op.g, 4) || !detail::aligned(m.op.f, 4)) bad("g/f outputs misaligned");
            out[nout++] = detail::make_span(m.op.g, vec, "g out");
            out[nout++] = detail::make_span(m.op.f, vec, "f out");
        }
    }
    for (int a = 0; a < nout; ++a) {
        for (int b = 0; b < nin; ++b)
            if (detail::overlap(out[a], in[b])) bad("output overlaps input or weight slot");
        for (int b = a + 1; b < nout; ++b)
            if (detail::overlap(out[a], out[b])) bad("two outputs overlap");
    }
}

template <class Op> class Plan {
public:
    Plan() = delete;
    Plan(const Plan &) = default;
    Plan &operator=(const Plan &) = delete;
    static Plan make(const JobsT<Op> &jb) {
        validate(jb);
        return Plan(jb);
    }
    JobsT<Op> jobs() const noexcept { return jb_; }
    bool valid() const noexcept { return valid_; }

private:
    JobsT<Op> jb_{};
    bool valid_ = false;
    explicit Plan(const JobsT<Op> &jb) noexcept : jb_(jb), valid_(true) {}
};

// ---- shared PACK16_T1 core (used by both host emulation and device kernel) -------------------------------------

namespace detail {

template <class Op, class Ad>
inline void eval_item_t1(const JobsT<Op> &jb, int mod_idx, int tok, int row, const Ad &ad) {
    ModT<Op> m = jb.m[0];
    if (mod_idx >= 1) m = jb.m[1];
    if (mod_idx >= 2) m = jb.m[2];

    const uint32_t *Ap = ad.ptr(reinterpret_cast<const uint32_t *>(m.g)) +
                         PACK_OFFSET / 4u + static_cast<size_t>(row / VL) * VL * WORDS + static_cast<size_t>(row % VL);
    const uint32_t *Bp = ad.ptr(reinterpret_cast<const uint32_t *>(m.f)) +
                         PACK_OFFSET / 4u + static_cast<size_t>(row / VL) * VL * WORDS + static_cast<size_t>(row % VL);
    const float *xt = ad.ptr(m.x) + static_cast<size_t>(tok) * static_cast<size_t>(m.ldx);

    auto run_one_mat = [&](const uint32_t *Wp) -> float {
        float c0 = 0.0f, c1 = 0.0f;
#pragma GCC unroll 4
        for (int q = 0; q < 4; ++q) {
            const uint32_t *pq = Wp + static_cast<size_t>(VL * 4 * q);
            c0 = accum_4words(c0, pq[0], pq[VL], pq[2 * VL], pq[3 * VL], xt + static_cast<size_t>(8 * q));
        }
#pragma GCC unroll 4
        for (int q = 0; q < 4; ++q) {
            const uint32_t *pq = Wp + static_cast<size_t>(VL * (16 + 4 * q));
            c1 = accum_4words(c1, pq[0], pq[VL], pq[2 * VL], pq[3 * VL], xt + static_cast<size_t>(32 + 8 * q));
        }
        return reduce_2chunks(c0, c1);
    };

    const float gv = run_one_mat(Ap);
    const float fv = run_one_mat(Bp);
    ad.op(m.op)(tok, row, gv, fv);
}

struct HostAd {
    template <class T> T *ptr(T *p) const noexcept { return p; }
    template <class Op> Op op(const Op &o) const noexcept { return o; }
};

} // namespace detail

template <class Op> inline void eval_host(const Plan<Op> &plan) {
    if (!plan.valid()) throw std::invalid_argument("ctl64w::eval_host: invalid plan");
    const JobsT<Op> jb = plan.jobs();
    for (int m = 0; m < jb.nm; ++m)
        for (int t = 0; t < jb.nt; ++t)
            for (int r = 0; r < ROWS; ++r) detail::eval_item_t1(jb, m, t, r, detail::HostAd{});
}

// ---- SYCL device kernel (ONLY 1 production kernel: Rows64WidePack16K<CtlOp>) -----------------------------------
#ifndef INK_CTL64W_HOST_ONLY

static_assert(PACK_OFFSET == ink::ctl64::PACK_OFFSET && F32_BYTES == ink::ctl64::F32_BYTES,
              "ctl64w must share exact in-place PACK16 offset with ink::ctl64");

namespace detail {
struct DevAd {
    template <class T> T *ptr(T *p) const noexcept { return gptr(p); }
    template <class Op> Op op(Op o) const noexcept {
        if constexpr (CtlOpLike<Op>) {
            o.cur = gptr(o.cur);
            o.msg = gptr(o.msg);
            o.y = gptr(o.y);
        } else if constexpr (DotOpLike<Op>) {
            o.g = gptr(o.g);
            o.f = gptr(o.f);
        }
        return o;
    }
};
} // namespace detail

template <class Op = CtlOp>
struct Rows64WidePack16K {
    JobsT<Op> jb;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    [[sycl::reqd_sub_group_size(SG)]] void operator()(sycl::nd_item<3> it) const {
        const int m_idx = static_cast<int>(it.get_group(0));
        const int tok = static_cast<int>(it.get_group(1));
        const int row = static_cast<int>(it.get_global_id(2));
        detail::eval_item_t1(jb, m_idx, tok, row, detail::DevAd{});
    }
};

template <class Op> inline sycl::event launch_pack16_t1(sycl::queue &q, const Plan<Op> &plan) {
    if (!plan.valid()) throw std::invalid_argument("ctl64w::launch_pack16_t1: invalid plan");
    const JobsT<Op> jb = plan.jobs();
    const sycl::nd_range<3> nr(
        sycl::range<3>(static_cast<size_t>(jb.nm), static_cast<size_t>(jb.nt), static_cast<size_t>(ROWS)),
        sycl::range<3>(1, 1, static_cast<size_t>(jb.wg)));
    return q.parallel_for(nr, Rows64WidePack16K<Op>{jb});
}

#endif // INK_CTL64W_HOST_ONLY

} // namespace ink::ctl64w
