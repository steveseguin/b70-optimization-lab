#pragma once
// ctl_out_norm_splitk.hpp: Mega-Win #61 Track D Bonus Screen #61D-3 (ink::ctlnorm_sk)
//
// Multi-WG subgroup-split fused FFN ctl_out + rms_norm: CtlOutNormSplitK<G> (G in {4, 8, 16})
//   - Splits the 16 PACK16-aligned RMS subgroups (each owning 144 rows: r = 16*sid + lane + 256*u, u=0..8)
//     across G work-groups per token, with 1 row/thread:
//       * G = 4  -> WG = 576 (36 SG16s/WG), 4*M WGs (16..32 WGs for M=4..8), 2.25 KiB SLM
//       * G = 8  -> WG = 288 (18 SG16s/WG), 8*M WGs (8..64 WGs for M=1..8),  1.125 KiB SLM
//       * G = 16 -> WG = 144 ( 9 SG16s/WG), 16*M WGs (16..128 WGs for M=1..8), 0.5625 KiB SLM
//   - 3-Phase execution (grf_size<128>, 0 B priv/spill):
//       1. Phase 1 (ctl_out): 1 row/thread via ctlnorm::detail::eval_ctl_row_t1 -> write ctl_y_t[r] & slm. Barrier #1.
//       2. Phase 2 (Partial RMS + Arrival): first 16/G SGs reduce u=0..8 in exact ascending order + sg_sum,
//          lane 0 stores ss_buf[tok*16 + sid]. All threads atomic_fence(acq_rel, device) + group_barrier.
//          lid==0 executes atomic fetch_add(1, acq_rel, device) on 64B-padded done_ctr[tok*16], broadcasts is_last.
//       3. Phase 3 (Last WG only, 0 barriers): atomic_fence(acquire, device), lid==0 resets done_ctr[tok*16] = 0,
//          all threads fold ss_buf[tok*16 + 0..15] in ascending order -> scale -> stream k=0..G-1 from ctl_y_t -> y_t.
//   - Safe for y == cur (e.g. FFN in-place fx) because Phase 3 only runs after all G WGs finish Phase 1.
//   - 0-ULP bit-exact vs ctl64::ctl_rows64 + ops::rms_norm in BOTH FMA and -DINK_NO_FMA.

#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

#include "ctl_out_norm_fused.hpp"

namespace ink::ctlnorm_sk {

inline constexpr int ROWS = ctlnorm::ROWS;       // 2304
inline constexpr int COLS = ctlnorm::COLS;       // 64
inline constexpr int VL = ctlnorm::VL;           // 16
inline constexpr int NSG_NORM = ctlnorm::NSG;    // 16
inline constexpr int MV = ctlnorm::MV;           // 9
inline constexpr int MAX_TOK = 8;                // DF2 M=1..8
inline constexpr int CTR_STRIDE = 16;            // 64B cache-line padding (16 uint32_t) per token counter

constexpr bool g_ok(int g) noexcept { return g == 2 || g == 4 || g == 8 || g == 16; }
constexpr int s_per_wg(int g) noexcept { return NSG_NORM / g; }
constexpr int wg_size(int g) noexcept { return (g == 2) ? 384 : (ROWS / g); }
constexpr int slm_floats(int g) noexcept { return ROWS / g; }
constexpr size_t ss_buf_floats(int max_tok) noexcept { return static_cast<size_t>(max_tok) * NSG_NORM; }
constexpr size_t done_ctr_u32(int max_tok) noexcept { return static_cast<size_t>(max_tok) * CTR_STRIDE; }

struct SplitFfnSpec {
    const uint8_t *g = nullptr;
    size_t g_bytes = 0;
    const uint8_t *f = nullptr;
    size_t f_bytes = 0;
    const float *x = nullptr;
    int ldx = COLS;
    size_t x_floats = 0;
    const float *cur = nullptr;
    size_t cur_floats = 0;
    const float *msg = nullptr;
    size_t msg_floats = 0;
    const float *w = nullptr;
    size_t w_floats = 0;
    float *ctl_y = nullptr;
    size_t ctl_y_floats = 0;
    float *y = nullptr;
    int ldy = ROWS;
    size_t y_floats = 0;
    float *ss_buf = nullptr;
    size_t ss_floats = 0;
    uint32_t *done_ctr = nullptr;
    size_t done_u32 = 0;
    bool packed_verified = false;
    int nt = 0;
    float eps = 1e-6f;
};

namespace detail {

inline bool aligned_ok(const void *p, size_t a) noexcept {
    return p && a != 0u && (reinterpret_cast<std::uintptr_t>(p) % a) == 0u;
}
inline bool ranges_overlap(const void *a, size_t na, const void *b, size_t nb) noexcept {
    if (!a || !b || na == 0u || nb == 0u) return false;
    const std::uintptr_t xa = reinterpret_cast<std::uintptr_t>(a);
    const std::uintptr_t xb = reinterpret_cast<std::uintptr_t>(b);
    if (na > std::numeric_limits<std::uintptr_t>::max() - xa ||
        nb > std::numeric_limits<std::uintptr_t>::max() - xb) return true;
    return xa < xb + nb && xb < xa + na;
}
inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::ctlnorm_sk::Plan: ") + msg);
}

} // namespace detail

class PlanSplitFfn {
public:
    PlanSplitFfn() = delete;
    PlanSplitFfn(const PlanSplitFfn &) = default;
    PlanSplitFfn(PlanSplitFfn &&) = default;
    PlanSplitFfn &operator=(const PlanSplitFfn &) = delete;
    PlanSplitFfn &operator=(PlanSplitFfn &&) = delete;

    static PlanSplitFfn make(const SplitFfnSpec &s) {
        detail::require(s.packed_verified, "packed weights must be verified");
        detail::require(s.nt >= 1 && s.nt <= MAX_TOK, "nt must be in [1, 8]");
        detail::require(std::isfinite(s.eps) && s.eps >= 0.0f, "eps must be finite non-negative");
        detail::require(s.ldx >= COLS && s.ldy >= ROWS, "ldx/ldy too small");
        detail::require(s.g && s.f && s.x && s.cur && s.msg && s.w && s.ctl_y && s.y && s.ss_buf && s.done_ctr,
                        "null pointer");
        detail::require(detail::aligned_ok(s.g, ctlnorm::W_ALIGN) && detail::aligned_ok(s.f, ctlnorm::W_ALIGN),
                        "g/f misaligned");
        detail::require(detail::aligned_ok(s.x, ctlnorm::X_ALIGN), "x misaligned");
        detail::require(detail::aligned_ok(s.cur, 4) && detail::aligned_ok(s.msg, 4) &&
                        detail::aligned_ok(s.w, 4) && detail::aligned_ok(s.ctl_y, 4) &&
                        detail::aligned_ok(s.y, 4) && detail::aligned_ok(s.ss_buf, 4) &&
                        detail::aligned_ok(s.done_ctr, 64), "buffer misaligned");
        const size_t x_need = static_cast<size_t>(s.nt - 1) * static_cast<size_t>(s.ldx) + COLS;
        const size_t r_need = static_cast<size_t>(s.nt) * ROWS;
        const size_t y_need = static_cast<size_t>(s.nt - 1) * static_cast<size_t>(s.ldy) + ROWS;
        const size_t ss_need = ss_buf_floats(s.nt);
        const size_t dc_need = done_ctr_u32(s.nt);
        detail::require(s.g_bytes >= ctlnorm::F32_BYTES && s.f_bytes >= ctlnorm::F32_BYTES, "g/f too small");
        detail::require(s.x_floats >= x_need && s.cur_floats >= r_need && s.msg_floats >= r_need &&
                        s.w_floats >= static_cast<size_t>(ROWS) && s.ctl_y_floats >= r_need &&
                        s.y_floats >= y_need && s.ss_floats >= ss_need && s.done_u32 >= dc_need,
                        "buffer capacity too small");
        const size_t cy_b = r_need * sizeof(float);
        const size_t y_b = y_need * sizeof(float);
        const size_t ss_b = ss_need * sizeof(float);
        const size_t dc_b = dc_need * sizeof(uint32_t);
        // ctl_y must not overlap inputs or scratch; y may alias cur (in-place fx)
        detail::require(!detail::ranges_overlap(s.ctl_y, cy_b, s.cur, cy_b) &&
                        !detail::ranges_overlap(s.ctl_y, cy_b, s.msg, cy_b) &&
                        !detail::ranges_overlap(s.ctl_y, cy_b, s.x, x_need * sizeof(float)) &&
                        !detail::ranges_overlap(s.ctl_y, cy_b, s.w, ROWS * sizeof(float)) &&
                        !detail::ranges_overlap(s.ctl_y, cy_b, s.ss_buf, ss_b) &&
                        !detail::ranges_overlap(s.ctl_y, cy_b, s.done_ctr, dc_b),
                        "ctl_y overlaps input/scratch");
        detail::require(!detail::ranges_overlap(s.y, y_b, s.msg, cy_b) &&
                        !detail::ranges_overlap(s.y, y_b, s.x, x_need * sizeof(float)) &&
                        !detail::ranges_overlap(s.y, y_b, s.w, ROWS * sizeof(float)) &&
                        !detail::ranges_overlap(s.y, y_b, s.ss_buf, ss_b) &&
                        !detail::ranges_overlap(s.y, y_b, s.done_ctr, dc_b) &&
                        !detail::ranges_overlap(s.ss_buf, ss_b, s.done_ctr, dc_b),
                        "y/ss_buf/done_ctr overlap");
        return PlanSplitFfn(s);
    }

    const SplitFfnSpec &spec() const noexcept { return spec_; }
    bool valid() const noexcept { return valid_; }

private:
    SplitFfnSpec spec_{};
    bool valid_ = false;
    explicit PlanSplitFfn(const SplitFfnSpec &s) noexcept : spec_(s), valid_(true) {}
};

template <int G>
struct CtlOutNormSplitK {
    static_assert(g_ok(G), "CtlOutNormSplitK: G must be 2, 4, 8, or 16");
    static constexpr int S_PER_WG = s_per_wg(G);
    static constexpr int WG = wg_size(G); // 384 (G=2, 3 rows/thr), 576 (G=4), 288 (G=8), or 144 (G=16)
    static constexpr int RPT = (G == 2) ? 3 : 1;
    static constexpr int PHASE3_ITERS = ROWS / WG; // 6 (G=2), 4 (G=4), 8 (G=8), 16 (G=16)

    const uint8_t *g;
    const uint8_t *f;
    const float *x;
    const float *cur;
    const float *msg;
    const float *w;
    float *ctl_y;
    float *y;
    float *ss_buf;
    uint32_t *done_ctr;
    int ldx;
    int ldy;
    float eps;
    sycl::local_accessor<float, 1> slm;      // [ROWS / G] floats
    sycl::local_accessor<uint32_t, 1> slm_f; // [1] u32 is_last broadcast

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<VL>};
    }

    void operator()(sycl::nd_item<2> it) const {
        const int tok = static_cast<int>(it.get_group(0));
        const int wg_g = static_cast<int>(it.get_group(1));
        const int lid = static_cast<int>(it.get_local_id(1));
        const int sg_id = lid >> 4;
        const int lane = lid & 15;

        const float *xt = ink::gptr(x) + static_cast<size_t>(tok) * static_cast<size_t>(ldx);
        const float *cur_t = ink::gptr(cur) + static_cast<size_t>(tok) * static_cast<size_t>(ROWS);
        const float *msg_t = ink::gptr(msg) + static_cast<size_t>(tok) * static_cast<size_t>(ROWS);
        float *cy_t = ink::gptr(ctl_y) + static_cast<size_t>(tok) * static_cast<size_t>(ROWS);
        float *ss_t = ink::gptr(ss_buf) + static_cast<size_t>(tok) * static_cast<size_t>(NSG_NORM);
        uint32_t *ctr_p = ink::gptr(done_ctr) + static_cast<size_t>(tok) * static_cast<size_t>(CTR_STRIDE);

        // Phase 1: ctl_out -> global ctl_y + local slm
        if constexpr (G == 2) {
            const int sub = lid >> 7;          // 0, 1, 2
            const int local_s = (lid & 127) >> 4; // 0..7
            const int sid = wg_g * S_PER_WG + local_s;
            const size_t pbase = ctlnorm::PACK_OFFSET_WORDS + static_cast<size_t>(sid) * 512u + static_cast<size_t>(lane);
            const uint32_t *Ap0 = ink::gptr(reinterpret_cast<const uint32_t *>(g)) + pbase;
            const uint32_t *Bp0 = ink::gptr(reinterpret_cast<const uint32_t *>(f)) + pbase;
            const int u0 = sub * 3;
#pragma clang loop unroll(disable)
            for (int j = 0; j < 3; ++j) {
                const int u = u0 + j;
                const size_t woff = static_cast<size_t>(u) * ctlnorm::ROW_BLK_WORDS;
                const int r = (sid << 4) + lane + u * ctlnorm::NORM_WG;
                const float yv = ctlnorm::detail::eval_ctl_row_t1(Ap0 + woff, Bp0 + woff, xt, cur_t, msg_t, r);
                cy_t[r] = yv;
                slm[(local_s * MV + u) * VL + lane] = yv;
            }
        } else {
            const int local_s = sg_id / MV;
            const int u = sg_id - local_s * MV;
            const int sid = wg_g * S_PER_WG + local_s;
            const int r = (sid << 4) + lane + u * ctlnorm::NORM_WG;
            const size_t pbase = ctlnorm::PACK_OFFSET_WORDS + static_cast<size_t>(sid) * 512u +
                                 static_cast<size_t>(u) * ctlnorm::ROW_BLK_WORDS + static_cast<size_t>(lane);
            const uint32_t *Ap = ink::gptr(reinterpret_cast<const uint32_t *>(g)) + pbase;
            const uint32_t *Bp = ink::gptr(reinterpret_cast<const uint32_t *>(f)) + pbase;
            const float yv = ctlnorm::detail::eval_ctl_row_t1(Ap, Bp, xt, cur_t, msg_t, r);
            cy_t[r] = yv;
            slm[(local_s * MV + u) * VL + lane] = yv;
        }
        sycl::group_barrier(it.get_group()); // Barrier #1

        // Phase 2: exact partial RMS over u=0..8 for each of the S_PER_WG RMS-subgroups in this WG
        if (sg_id < S_PER_WG) {
            const int ls = sg_id;
            const int my_sid = wg_g * S_PER_WG + ls;
            float s = 0.0f;
#pragma unroll
            for (int uu = 0; uu < MV; ++uu) {
                const float v = slm[(ls * MV + uu) * VL + lane];
                s = ink::mac(s, v, v);
            }
            const float sg_tot = ink::sg_sum(it.get_sub_group(), s);
            if (lane == 0) ss_t[my_sid] = sg_tot;
        }

        // Flush all global writes (cy_t and ss_t) to device scope before WG arrival increment
        // Release-only avoids L1 invalidation on the G-1 non-last WGs; only the last WG acquires below.
        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
        sycl::group_barrier(it.get_group()); // Barrier #2

        if (lid == 0) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::acq_rel, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                ctr(*ctr_p);
            const uint32_t old = ctr.fetch_add(1u);
            slm_f[0] = (old == static_cast<uint32_t>(G - 1)) ? 1u : 0u;
        }
        sycl::group_barrier(it.get_group()); // Barrier #3
        if (slm_f[0] == 0u) return;

        // Phase 3 (Last WG only, 0 barriers): acquire device writes, reset counter, normalize all 2304 rows
        sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
        if (lid == 0) {
            sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                             sycl::access::address_space::global_space>
                ctr(*ctr_p);
            ctr.store(0u);
        }

        float tot = 0.0f;
#pragma unroll
        for (int i = 0; i < NSG_NORM; ++i) tot += ss_t[i];
        const float scale = 1.0f / sycl::sqrt(tot / static_cast<float>(ROWS) + eps);

        const float *wg_w = ink::gptr(w);
        float *y_t = ink::gptr(y) + static_cast<size_t>(tok) * static_cast<size_t>(ldy);
#pragma unroll
        for (int k = 0; k < PHASE3_ITERS; ++k) {
            const int rr = k * WG + lid;
            y_t[rr] = (cy_t[rr] * scale) * wg_w[rr];
        }
    }
};

template <int G>
inline sycl::event launch_split_ffn(sycl::queue &q, const PlanSplitFfn &plan) {
    static_assert(g_ok(G), "ctlnorm_sk::launch_split_ffn: G must be 2, 4, 8, or 16");
    detail::require(plan.valid(), "launch_split_ffn: invalid plan");
    const SplitFfnSpec &s = plan.spec();
    constexpr size_t WG = static_cast<size_t>(wg_size(G));
    constexpr size_t SLM = static_cast<size_t>(slm_floats(G));
    const sycl::nd_range<2> nr(
        sycl::range<2>(static_cast<size_t>(s.nt), static_cast<size_t>(G) * WG),
        sycl::range<2>(1, WG));
    return q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float, 1> slm(SLM, h);
        sycl::local_accessor<uint32_t, 1> slm_f(1, h);
        h.parallel_for(nr, CtlOutNormSplitK<G>{
                               s.g, s.f, s.x, s.cur, s.msg, s.w, s.ctl_y, s.y, s.ss_buf, s.done_ctr,
                               s.ldx, s.ldy, s.eps, slm, slm_f});
    });
}

} // namespace ink::ctlnorm_sk
