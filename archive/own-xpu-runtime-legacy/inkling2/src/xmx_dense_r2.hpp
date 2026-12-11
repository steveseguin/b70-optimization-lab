#pragma once
// xmx_dense_r2.hpp: Win #50B-v2 — G2 K-Group-Folding ESIMD Attention-Input & Attention-Output Kernels
//                   (XWoG2M1, XDenseG2M1, XWoG2M28, XDenseG2M28).
//
// Hardware-driven design (Arc Pro B70 = 32 Xe2 cores / 256 XVEs; residency measured empirically):
//   - Keeps ALL `nrb` work-groups (16 rows per WG, 144 WGs on w:attn_output, full nrb across all jobs on
//     w:attn_in_xe) for full 32-core MLP saturation and zero wave-tail imbalance.
//   - Halves work-group width via G2 K-group folding: `ng_thr = (ng + 1) / 2` threads/WG (12->6 on WO 3072,
//     6->3 on TP=2 1536, 3->2 on TP=4 768, 9->5 on EJ 2304, 1->1 on 256).
//   - Each thread computes K-group `g0 = 2*ti`, stores to transposed SLM, then (if `g0 + 1 < ng`) computes
//     `g1 = 2*ti + 1` sequentially reusing the EXACT same accumulator registers -> 0 B private, 0 B spill,
//     <= 6 KiB SLM @ MR=8, half the barrier participants, and drops the 16-GRF pinned `zero` via 2-arg
//     `ex::dpas<8, MR, float>(B, ab)`.
//   - 100% 0-ULP bit-exact with incumbent xd::XWoQ8 / xd::XDGroupEJ / xdm28::XWoQ8Fast / xdm28::XDGroupEJFast /
//     q6c::XQ6C in both FMA and -DINK_NO_FMA (including true uncontracted M=1 EjTail under -DINK_NO_FMA via
//     opaque runtime zero bit-barrier `zmask = (uint32_t)(tl.sc < -1e30f)` inside `mac16_tail`).
//
// Host-only verification: define INK_XDR2_HOST_ONLY before including to compile all Plan validators and
// host reference emulators under pure C++20 without SYCL. Zero macros are left defined by this header.

#ifndef INK_XDR2_HOST_ONLY
#include "xmx_esimd.hpp"
#include "xmx_q6e_compact.hpp"
#endif

#include <bit>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace ink::xdr2 {

#ifndef INK_XDR2_HOST_ONLY
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace ex = sycl::ext::intel::esimd::xmx;
#endif

inline constexpr int ROWS = 16;
inline constexpr int COLS_BLK = 256;
inline constexpr int NGM = 12;
inline constexpr int COLS_MAX = NGM * COLS_BLK; // 3072
inline constexpr int JOBS_MAX = 8;
inline constexpr int LIM14 = 1 << 14;
inline constexpr int WO_COLS = 3072;

inline constexpr int EK_Q8 = 0;
inline constexpr int EK_BF = 1;
inline constexpr int EK_Q6 = 2;

inline constexpr size_t TG_Q8 = 4352u;
inline constexpr size_t TG_Q6E = 5120u;
inline constexpr size_t TG_BF = 8192u;
inline constexpr size_t Q6C_BODY = 3328u;
inline constexpr size_t Q6C_DB = 32u;
inline constexpr size_t Q6C_TILE = 3360u;
inline constexpr size_t Q6C_NIB_OFF = 0u;
inline constexpr size_t Q6C_CR_OFF = 2048u;
inline constexpr size_t Q6C_SC_OFF = 3072u;

#ifndef INK_XDR2_HOST_ONLY
static_assert(JOBS_MAX == xd::EJ_MAX, "JOBS_MAX mismatch");
static_assert(WO_COLS == xd::WO_COLS, "WO_COLS mismatch");
static_assert(EK_Q8 == xd::EK_Q8 && EK_BF == xd::EK_BF && EK_Q6 == xd::EK_Q6, "EK enum mismatch");
static_assert(TG_Q8 == (size_t)xd::TG && TG_Q6E == (size_t)xd::TG6, "Q8E/Q6E group byte size mismatch");
static_assert(Q6C_BODY == (size_t)q6c::BODY && Q6C_DB == (size_t)q6c::DB && Q6C_TILE == (size_t)q6c::TILE,
              "Q6C tile byte size mismatch");
static_assert(Q6C_NIB_OFF == (size_t)q6c::NIB_OFF && Q6C_CR_OFF == (size_t)q6c::CR_OFF &&
                  Q6C_SC_OFF == (size_t)q6c::SC_OFF,
              "Q6C offset mismatch");
#endif

// Compact 32-byte per-job descriptor for G2 multi-job launches (identical size/alignment to xd::EJob).
struct EjG2Job {
    const uint8_t *W = nullptr;
    const void *in = nullptr; // const float* for M=1 (XS), const uint16_t* for M=2..8 (PE parts)
    float *y = nullptr;
    int lk = 0;  // ldy | (rows << 14) | (kind << 28)
    int rb0 = 0; // starting 16-row block index (= starting WG index) for this job
};

struct EjG2Jobs {
    EjG2Job j[JOBS_MAX]{};
    int nj = 0;
    int nrb = 0;
};

struct EjG2Tail {
    const float *cv = nullptr;
    const float *si = nullptr;
    float *so = nullptr;
    float *stok = nullptr;
    const float *res = nullptr;
    float *fo = nullptr;
    size_t sst = 0;
    float sc = 0.0f;
};

struct EjG2None {};

struct JobSpecM1 {
    const void *w = nullptr;
    size_t w_bytes = 0;
    int kind = EK_Q8;
    int rows = 0;
    const float *x = nullptr;
    size_t x_bytes = 0;
    float *y = nullptr;
    size_t y_bytes = 0;
    int ldy = 0;
};

struct JobSpecM28 {
    const void *w = nullptr;
    size_t w_bytes = 0;
    int kind = EK_Q8;
    int rows = 0;
    const uint16_t *p = nullptr;
    size_t p_bytes = 0;
    float *y = nullptr;
    size_t y_bytes = 0;
    int ldy = 0;
};

struct TailSpec {
    const float *cv = nullptr;
    size_t cv_floats = 0;
    const float *si = nullptr;
    size_t si_floats = 0;
    float *so = nullptr;
    size_t so_floats = 0;
    float *stok = nullptr;
    size_t stok_floats = 0;
    const float *res = nullptr;
    size_t res_floats = 0;
    float *fo = nullptr;
    size_t fo_floats = 0;
    size_t sst = 0;
    float sc = 0.0f;
};

namespace detail {

inline bool mul_ok(size_t a, size_t b, size_t &r) noexcept { return !__builtin_mul_overflow(a, b, &r); }
inline bool add_ok(size_t a, size_t b, size_t &r) noexcept { return !__builtin_add_overflow(a, b, &r); }
inline bool aligned(const void *p, size_t a) noexcept { return p && (reinterpret_cast<uintptr_t>(p) % a == 0); }

struct Range {
    uintptr_t a = 0;
    uintptr_t b = 0;
};

inline bool overlap(const Range &x, const Range &y) noexcept { return x.a < y.b && y.a < x.b; }

inline bool make_range(const void *p, size_t n, Range &r) noexcept {
    if (!p) return false;
    const uintptr_t a = reinterpret_cast<uintptr_t>(p);
    if (n > UINTPTR_MAX - a) return false;
    r = Range{a, a + n};
    return true;
}

[[noreturn]] inline void refuse(const char *what) { throw std::invalid_argument(std::string("xdr2::Plan: ") + what); }

constexpr size_t unit_bytes(int kind, bool has_q6c) noexcept {
    return kind == EK_BF ? TG_BF : (kind == EK_Q6 ? (has_q6c ? Q6C_TILE : TG_Q6E) : TG_Q8);
}

inline void validate_tail(const TailSpec &ts, int rows, int mst, int ldy, bool allow_stok,
                          const Range &rw, const Range &rin, const Range &ry, EjG2Tail &out) {
    if (rows < 16 || rows % 16) refuse("tail rows % 16");
    if (!aligned(ts.cv, 4) || !aligned(ts.si, 4) || !aligned(ts.so, 4)) refuse("tail cv/si/so 4-byte alignment");
    if (!std::isfinite(ts.sc) || !(ts.sc >= -1e30f)) refuse("tail sc must be finite and >= -1e30f");

    const size_t cv_need = (size_t)rows * 4u;
    const size_t st_need = (size_t)rows * 3u;
    if (ts.cv_floats < cv_need || ts.si_floats < st_need || ts.so_floats < st_need)
        refuse("tail cv/si/so capacity too small");

    size_t cv_bytes = 0, st_bytes = 0;
    if (!mul_ok(cv_need, sizeof(float), cv_bytes) || !mul_ok(st_need, sizeof(float), st_bytes))
        refuse("tail cv/si/so byte size overflow");

    Range rcv{}, rsi{}, rso{}, rstok{}, rres{}, rfo{};
    if (!make_range(ts.cv, cv_bytes, rcv) || !make_range(ts.si, st_bytes, rsi) || !make_range(ts.so, st_bytes, rso))
        refuse("tail cv/si/so address overflow");

    if (overlap(ry, rcv) || overlap(ry, rsi) || overlap(ry, rso)) refuse("y overlaps tail buffers");
    if (overlap(rso, rw) || overlap(rso, rin) || overlap(rso, rcv)) refuse("so overlaps inputs");
    if (ts.so != ts.si && overlap(rso, rsi)) refuse("so partially overlaps si");

    if (ts.stok) {
        if (!allow_stok) refuse("tail stok unsupported for M=1");
        if (!aligned(ts.stok, 4) || ts.sst == 0) refuse("tail stok alignment or sst");
        if (mst > 2 && ts.sst < st_need) refuse("tail sst < 3*rows");
        if (mst > 1) {
            size_t off = 0, stok_need = 0, stok_bytes = 0;
            if (!mul_ok((size_t)(mst - 2), ts.sst, off) || !add_ok(off, st_need, stok_need) ||
                !mul_ok(stok_need, sizeof(float), stok_bytes))
                refuse("tail stok size overflow");
            if (ts.stok_floats < stok_need) refuse("tail stok capacity too small");
            if (!make_range(ts.stok, stok_bytes, rstok)) refuse("tail stok address overflow");
            if (overlap(rstok, rw) || overlap(rstok, rin) || overlap(rstok, ry) || overlap(rstok, rcv) ||
                overlap(rstok, rsi) || overlap(rstok, rso))
                refuse("stok overlaps another buffer");
        }
    }

    if (ts.res) {
        if (!aligned(ts.res, 16) || !aligned(ts.fo, 16)) refuse("tail res/fo 16-byte alignment");
        size_t rf_need = 0, rf_bytes = 0, t = 0;
        if (!mul_ok((size_t)(mst - 1), (size_t)ldy, t) || !add_ok(t, (size_t)rows, rf_need) ||
            !mul_ok(rf_need, sizeof(float), rf_bytes))
            refuse("tail res/fo size overflow");
        if (ts.res_floats < rf_need || ts.fo_floats < rf_need) refuse("tail res/fo capacity too small");
        if (!make_range(ts.res, rf_bytes, rres) || !make_range(ts.fo, rf_bytes, rfo))
            refuse("tail res/fo address overflow");
        if (overlap(ry, rres) || overlap(ry, rfo) || overlap(rso, rres) || overlap(rso, rfo) || overlap(rfo, rw) ||
            overlap(rfo, rin) || overlap(rfo, rcv) || overlap(rfo, rsi) || overlap(rfo, rres))
            refuse("fo/res overlaps another buffer");
        if (ts.stok && mst > 1 && (overlap(rfo, rstok) || overlap(rres, rstok))) refuse("fo/res overlaps stok");
    }

    out = EjG2Tail{ts.cv, ts.si, ts.so, ts.stok, ts.res, ts.fo, ts.sst, ts.sc};
}

} // namespace detail

// ---- Host-validated immutable Plans (fail-closed, default-init deleted) ----------------------------------------

// Plan 1: Single-job M=1 Q8E w:attn_output with G2 K-group folding (works for ALL ng in 1..12, FMA & INK_NO_FMA tail).
class WoG2M1Plan {
public:
    WoG2M1Plan() = delete;
    WoG2M1Plan(const WoG2M1Plan &) = default;
    WoG2M1Plan(WoG2M1Plan &&) = default;
    WoG2M1Plan &operator=(const WoG2M1Plan &) = delete;
    WoG2M1Plan &operator=(WoG2M1Plan &&) = delete;

    static WoG2M1Plan make(int rows, int cols, const uint8_t *W, size_t w_bytes,
                           const float *x, size_t x_bytes, float *y, size_t y_bytes, const TailSpec *ts = nullptr) {
        using namespace detail;
        if (cols < COLS_BLK || cols > COLS_MAX || cols % COLS_BLK != 0) refuse("cols must be in 256..3072 % 256");
        if (rows < 16 || rows >= LIM14 || rows % 16 != 0) refuse("rows must be in 16..16368 % 16");
        if (!aligned(W, 16) || !aligned(x, 16) || !aligned(y, 16)) refuse("W/x/y 16-byte alignment");

        const int ng = cols / COLS_BLK;
        const int nrb = rows / 16;
        size_t units = 0, w_need = 0, x_need = 0, y_need = 0;
        if (!mul_ok((size_t)nrb, (size_t)ng, units) || !mul_ok(units, TG_Q8, w_need))
            refuse("weight byte size overflow");
        if (!mul_ok((size_t)cols, sizeof(float), x_need) || !mul_ok((size_t)rows, sizeof(float), y_need))
            refuse("x/y byte size overflow");
        if (w_bytes < w_need) refuse("W capacity too small");
        if (x_bytes < x_need) refuse("x capacity too small");
        if (y_bytes < y_need) refuse("y capacity too small");

        Range rw{}, rx{}, ry{};
        if (!make_range(W, w_need, rw) || !make_range(x, x_need, rx) || !make_range(y, y_need, ry))
            refuse("W/x/y pointer range overflow");
        if (overlap(ry, rw) || overlap(ry, rx)) refuse("y overlaps W or x");

        bool has_tail = false;
        EjG2Tail tl{};
        if (ts && ts->cv) {
            validate_tail(*ts, rows, 1, rows, /*allow_stok=*/false, rw, rx, ry, tl);
            has_tail = true;
        }
        return WoG2M1Plan(rows, cols, W, x, y, has_tail, tl);
    }

    int rows() const noexcept { return rows_; }
    int cols() const noexcept { return cols_; }
    int nrb() const noexcept { return rows_ / 16; }
    int ng() const noexcept { return cols_ / COLS_BLK; }
    int local_size() const noexcept { return (ng() + 1) / 2; }
    int num_wgs() const noexcept { return nrb(); }
    size_t threads() const noexcept { return (size_t)num_wgs() * (size_t)local_size(); }
    bool has_tail() const noexcept { return has_tail_; }
    const uint8_t *W() const noexcept { return W_; }
    const float *x() const noexcept { return x_; }
    float *y() const noexcept { return y_; }
    const EjG2Tail &tail() const noexcept { return tl_; }

private:
    WoG2M1Plan(int rows, int cols, const uint8_t *W, const float *x, float *y, bool ht, EjG2Tail tl) noexcept
        : rows_(rows), cols_(cols), has_tail_(ht), W_(W), x_(x), y_(y), tl_(tl) {}
    int rows_, cols_;
    bool has_tail_;
    const uint8_t *W_;
    const float *x_;
    float *y_;
    EjG2Tail tl_;
};

// Plan 2: Multi-job M=1 w:attn_in_xe with G2 K-group folding (Q8E / BFE incl. 8-row tails / Q6E / Q6C, XS split inside).
class EjG2M1Plan {
public:
    EjG2M1Plan() = delete;
    EjG2M1Plan(const EjG2M1Plan &) = default;
    EjG2M1Plan(EjG2M1Plan &&) = default;
    EjG2M1Plan &operator=(const EjG2M1Plan &) = delete;
    EjG2M1Plan &operator=(EjG2M1Plan &&) = delete;

    static EjG2M1Plan make(bool has_q6c, int cols, const JobSpecM1 *js, int nj) {
        using namespace detail;
        if (cols < COLS_BLK || cols > COLS_MAX || cols % COLS_BLK != 0) refuse("cols must be in 256..3072 % 256");
        if (!js || nj < 1 || nj > JOBS_MAX) refuse("nj out of [1, 8]");

        const int ng = cols / COLS_BLK;
        size_t x_need = 0;
        if (!mul_ok((size_t)cols, sizeof(float), x_need)) refuse("x byte size overflow");

        EjG2M1Plan plan(has_q6c, cols);
        Range rw[JOBS_MAX]{}, rx[JOBS_MAX]{}, ry[JOBS_MAX]{};

        for (int k = 0; k < nj; ++k) {
            const JobSpecM1 &s = js[k];
            if (s.kind != EK_Q8 && s.kind != EK_BF && s.kind != EK_Q6) refuse("invalid job kind");
            const int rmod = (s.kind == EK_BF) ? 8 : 16;
            if (s.rows < rmod || s.rows >= LIM14 || s.rows % rmod != 0) refuse("job rows invalid");
            const int ldy = (s.ldy == 0) ? s.rows : s.ldy;
            if (ldy < s.rows || ldy >= LIM14 || ldy % 4 != 0) refuse("job ldy invalid");
            const size_t wal = (s.kind == EK_Q6 && has_q6c) ? 64u : 16u;
            if (!aligned(s.w, wal)) refuse("job W alignment (64B for Q6C, 16B otherwise)");
            if (!aligned(s.x, 16) || !aligned(s.y, 16)) refuse("job x/y 16-byte alignment");

            const int nrb = (s.rows + 15) / 16;
            size_t units = 0, w_need = 0, y_need = 0;
            if (!mul_ok((size_t)nrb, (size_t)ng, units) || !mul_ok(units, unit_bytes(s.kind, has_q6c), w_need))
                refuse("job weight byte size overflow");
            if (!mul_ok((size_t)s.rows, sizeof(float), y_need)) refuse("job output byte size overflow");
            if (s.w_bytes < w_need) refuse("job weight capacity too small");
            if (s.x_bytes < x_need) refuse("job x capacity too small");
            if (s.y_bytes < y_need) refuse("job output capacity too small");

            if (!make_range(s.w, w_need, rw[k]) || !make_range(s.x, x_need, rx[k]) || !make_range(s.y, y_need, ry[k]))
                refuse("job pointer range overflow");

            if (plan.jb_.nrb > INT_MAX - nrb) refuse("total row-block count overflow");
            plan.jb_.j[k] = EjG2Job{static_cast<const uint8_t *>(s.w), s.x, s.y,
                                    ldy | (s.rows << 14) | (s.kind << 28), plan.jb_.nrb};
            plan.jb_.nrb += nrb;
        }
        plan.jb_.nj = nj;

        for (int a = 0; a < nj; ++a) {
            for (int b = 0; b < nj; ++b) {
                if (overlap(ry[a], rw[b]) || overlap(ry[a], rx[b])) refuse("output overlaps weights or inputs");
                if (a != b && overlap(ry[a], ry[b])) refuse("two outputs overlap");
            }
        }
        return plan;
    }

    bool has_q6c() const noexcept { return has_q6c_; }
    int cols() const noexcept { return cols_; }
    int ng() const noexcept { return cols_ / COLS_BLK; }
    int local_size() const noexcept { return (ng() + 1) / 2; }
    int num_wgs() const noexcept { return jb_.nrb; }
    const EjG2Jobs &jobs() const noexcept { return jb_; }
    size_t threads() const noexcept { return (size_t)num_wgs() * (size_t)local_size(); }

private:
    EjG2M1Plan(bool has_q6c, int cols) noexcept : cols_(cols), has_q6c_(has_q6c) {}
    int cols_;
    bool has_q6c_;
    EjG2Jobs jb_{};
};

// Plan 3: Single-job M=2..8 Q8E w:attn_output with G2 K-group folding (optional EjTail in FMA build).
class WoG2M28Plan {
public:
    WoG2M28Plan() = delete;
    WoG2M28Plan(const WoG2M28Plan &) = default;
    WoG2M28Plan(WoG2M28Plan &&) = default;
    WoG2M28Plan &operator=(const WoG2M28Plan &) = delete;
    WoG2M28Plan &operator=(WoG2M28Plan &&) = delete;

    static WoG2M28Plan make(int mr, int rows, int cols, int mst, int ldy, const uint8_t *W, size_t w_bytes,
                            const uint16_t *P, size_t p_bytes, float *y, size_t y_bytes, const TailSpec *ts = nullptr) {
        using namespace detail;
        if (mr != 2 && mr != 4 && mr != 8) refuse("mr must be 2, 4 or 8");
        if (cols < COLS_BLK || cols > COLS_MAX || cols % COLS_BLK != 0) refuse("cols must be in 256..3072 % 256");
        if (mst < 1 || mst > mr) refuse("mst out of [1, mr]");
        if (rows < 16 || rows >= LIM14 || rows % 16 != 0) refuse("rows must be in 16..16368 % 16");
        if (ldy < rows || ldy >= LIM14 || ldy % 4 != 0) refuse("ldy invalid");
        if (!aligned(W, 16) || !aligned(P, 16) || !aligned(y, 16)) refuse("W/P/y 16-byte alignment");

        const int ng = cols / COLS_BLK;
        const int nrb = rows / 16;
        size_t units = 0, w_need = 0, pe_elems = 0, pe_bytes = 0, y_off = 0, y_elems = 0, y_need = 0;
        if (!mul_ok((size_t)nrb, (size_t)ng, units) || !mul_ok(units, TG_Q8, w_need))
            refuse("weight byte size overflow");
        if (!mul_ok((size_t)3u * (size_t)cols, (size_t)mr, pe_elems) || !mul_ok(pe_elems, sizeof(uint16_t), pe_bytes))
            refuse("PE byte size overflow");
        if (!mul_ok((size_t)(mst - 1), (size_t)ldy, y_off) || !add_ok(y_off, (size_t)rows, y_elems) ||
            !mul_ok(y_elems, sizeof(float), y_need))
            refuse("output byte size overflow");
        if (w_bytes < w_need) refuse("W capacity too small");
        if (p_bytes < pe_bytes) refuse("P capacity too small");
        if (y_bytes < y_need) refuse("y capacity too small");

        Range rw{}, rp{}, ry{};
        if (!make_range(W, w_need, rw) || !make_range(P, pe_bytes, rp) || !make_range(y, y_need, ry))
            refuse("W/P/y pointer range overflow");
        if (overlap(ry, rw) || overlap(ry, rp)) refuse("y overlaps W or P");

        bool has_tail = false;
        EjG2Tail tl{};
        if (ts && ts->cv) {
#ifdef INK_NO_FMA
            refuse("M>1 tail unsupported in INK_NO_FMA build");
#endif
            validate_tail(*ts, rows, mst, ldy, /*allow_stok=*/true, rw, rp, ry, tl);
            has_tail = true;
        }
        return WoG2M28Plan(mr, rows, cols, mst, ldy, W, P, y, has_tail, tl);
    }

    int mr() const noexcept { return mr_; }
    int rows() const noexcept { return rows_; }
    int cols() const noexcept { return cols_; }
    int mst() const noexcept { return mst_; }
    int ldy() const noexcept { return ldy_; }
    int nrb() const noexcept { return rows_ / 16; }
    int ng() const noexcept { return cols_ / COLS_BLK; }
    int local_size() const noexcept { return (ng() + 1) / 2; }
    int num_wgs() const noexcept { return nrb(); }
    size_t threads() const noexcept { return (size_t)num_wgs() * (size_t)local_size(); }
    bool has_tail() const noexcept { return has_tail_; }
    const uint8_t *W() const noexcept { return W_; }
    const uint16_t *P() const noexcept { return P_; }
    float *y() const noexcept { return y_; }
    const EjG2Tail &tail() const noexcept { return tl_; }

private:
    WoG2M28Plan(int mr, int rows, int cols, int mst, int ldy, const uint8_t *W, const uint16_t *P, float *y,
                bool ht, EjG2Tail tl) noexcept
        : mr_(mr), rows_(rows), cols_(cols), mst_(mst), ldy_(ldy), has_tail_(ht), W_(W), P_(P), y_(y), tl_(tl) {}
    int mr_, rows_, cols_, mst_, ldy_;
    bool has_tail_;
    const uint8_t *W_;
    const uint16_t *P_;
    float *y_;
    EjG2Tail tl_;
};

// Plan 4: Multi-job M=2..8 w:attn_in_xe with G2 K-group folding (Q8E / BFE incl. 8-row tails / Q6E / Q6C).
class EjG2M28Plan {
public:
    EjG2M28Plan() = delete;
    EjG2M28Plan(const EjG2M28Plan &) = default;
    EjG2M28Plan(EjG2M28Plan &&) = default;
    EjG2M28Plan &operator=(const EjG2M28Plan &) = delete;
    EjG2M28Plan &operator=(EjG2M28Plan &&) = delete;

    static EjG2M28Plan make(int mr, bool has_q6c, int cols, int mst, const JobSpecM28 *js, int nj) {
        using namespace detail;
        if (mr != 2 && mr != 4 && mr != 8) refuse("mr must be 2, 4 or 8");
        if (cols < COLS_BLK || cols > COLS_MAX || cols % COLS_BLK != 0) refuse("cols must be in 256..3072 % 256");
        if (mst < 1 || mst > mr) refuse("mst out of [1, mr]");
        if (!js || nj < 1 || nj > JOBS_MAX) refuse("nj out of [1, 8]");

        const int ng = cols / COLS_BLK;
        size_t pe_elems = 0, pe_bytes = 0;
        if (!mul_ok((size_t)3u * (size_t)cols, (size_t)mr, pe_elems) || !mul_ok(pe_elems, sizeof(uint16_t), pe_bytes))
            refuse("PE buffer size overflow");

        EjG2M28Plan plan(mr, has_q6c, cols, mst);
        Range rw[JOBS_MAX]{}, rp[JOBS_MAX]{}, ry[JOBS_MAX]{};

        for (int k = 0; k < nj; ++k) {
            const JobSpecM28 &s = js[k];
            if (s.kind != EK_Q8 && s.kind != EK_BF && s.kind != EK_Q6) refuse("invalid job kind");
            const int rmod = (s.kind == EK_BF) ? 8 : 16;
            if (s.rows < rmod || s.rows >= LIM14 || s.rows % rmod != 0) refuse("job rows invalid");
            if (s.ldy < s.rows || s.ldy >= LIM14 || s.ldy % 4 != 0) refuse("job ldy invalid");
            const size_t wal = (s.kind == EK_Q6 && has_q6c) ? 64u : 16u;
            if (!aligned(s.w, wal)) refuse("job W alignment (64B for Q6C, 16B otherwise)");
            if (!aligned(s.p, 16) || !aligned(s.y, 16)) refuse("job P/y 16-byte alignment");

            const int nrb = (s.rows + 15) / 16;
            size_t units = 0, w_need = 0;
            if (!mul_ok((size_t)nrb, (size_t)ng, units) || !mul_ok(units, unit_bytes(s.kind, has_q6c), w_need))
                refuse("job weight byte size overflow");
            if (s.w_bytes < w_need) refuse("job weight capacity too small");
            if (s.p_bytes < pe_bytes) refuse("job PE capacity too small");

            size_t y_stride_off = 0, y_elems = 0, y_need = 0;
            if (!mul_ok((size_t)(mst - 1), (size_t)s.ldy, y_stride_off) ||
                !add_ok(y_stride_off, (size_t)s.rows, y_elems) || !mul_ok(y_elems, sizeof(float), y_need))
                refuse("job output byte size overflow");
            if (s.y_bytes < y_need) refuse("job output capacity too small");

            if (!make_range(s.w, w_need, rw[k]) || !make_range(s.p, pe_bytes, rp[k]) || !make_range(s.y, y_need, ry[k]))
                refuse("job pointer range overflow");

            if (plan.jb_.nrb > INT_MAX - nrb) refuse("total row-block count overflow");
            plan.jb_.j[k] = EjG2Job{static_cast<const uint8_t *>(s.w), s.p, s.y,
                                    s.ldy | (s.rows << 14) | (s.kind << 28), plan.jb_.nrb};
            plan.jb_.nrb += nrb;
        }
        plan.jb_.nj = nj;

        for (int a = 0; a < nj; ++a) {
            for (int b = 0; b < nj; ++b) {
                if (overlap(ry[a], rw[b]) || overlap(ry[a], rp[b])) refuse("output overlaps weights or inputs");
                if (a != b && overlap(ry[a], ry[b])) refuse("two outputs overlap");
            }
        }
        return plan;
    }

    int mr() const noexcept { return mr_; }
    bool has_q6c() const noexcept { return has_q6c_; }
    int cols() const noexcept { return cols_; }
    int mst() const noexcept { return mst_; }
    int ng() const noexcept { return cols_ / COLS_BLK; }
    int local_size() const noexcept { return (ng() + 1) / 2; }
    int cm() const noexcept { return cols_ | (mst_ << 16); }
    int num_wgs() const noexcept { return jb_.nrb; }
    const EjG2Jobs &jobs() const noexcept { return jb_; }
    size_t threads() const noexcept { return (size_t)num_wgs() * (size_t)local_size(); }

private:
    EjG2M28Plan(int mr, bool has_q6c, int cols, int mst) noexcept : mr_(mr), cols_(cols), mst_(mst), has_q6c_(has_q6c) {}
    int mr_, cols_, mst_;
    bool has_q6c_;
    EjG2Jobs jb_{};
};

// ---- Pure-C++ Host Reference Emulators (exact bit-for-bit oracle for Tier-0 ASan+UBSan tests) ------------------

namespace host_ref {

inline uint16_t bf16_rn(float f) noexcept {
    const uint32_t u = std::bit_cast<uint32_t>(f);
    return static_cast<uint16_t>((u + 0x7fffu + ((u >> 16) & 1u)) >> 16);
}

inline float bf16_to_f32(uint16_t h) noexcept {
    return std::bit_cast<float>(static_cast<uint32_t>(h) << 16);
}

inline void split3_f32(float x, uint16_t &a, uint16_t &b, uint16_t &c) noexcept {
    a = bf16_rn(x);
    const float r1 = x - bf16_to_f32(a);
    b = bf16_rn(r1);
    const float r2 = r1 - bf16_to_f32(b);
    c = bf16_rn(r2);
}

// Exact IEEE-754 binary16 -> binary32 bit conversion (matches q6c::h2f_bits, preserving subnormals & quieting NaNs).
inline float fp16_to_f32_exact(uint16_t h) noexcept {
    const uint32_t s = static_cast<uint32_t>(h & 0x8000u) << 16;
    const uint32_t e = (h >> 10) & 0x1fu;
    const uint32_t m = h & 0x3ffu;
    uint32_t bits = 0u;
    if (e == 0u) {
        if (m == 0u) {
            bits = s;
        } else {
            const float fm = static_cast<float>(m);
            const uint32_t fu = std::bit_cast<uint32_t>(fm);
            bits = s | (fu - (24u << 23));
        }
    } else if (e == 31u) {
        const uint32_t top = 0x7f800000u | (m << 13);
        bits = s | (m == 0u ? top : (top | 0x00400000u));
    } else {
        bits = s | ((e + 112u) << 23) | (m << 13);
    }
    return std::bit_cast<float>(bits);
}

// Exact Q6C code decode matching q6c::code_q6c (signed 6-bit two's complement).
inline int8_t q6c_decode_code(const uint8_t *wp, int step, int k, int n) noexcept {
    uint32_t nb = 0, cr = 0;
    std::memcpy(&nb, wp + Q6C_NIB_OFF + 128 * step + 4 * (16 * (k >> 3) + n), 4);
    std::memcpy(&cr, wp + Q6C_CR_OFF + 64 * step + 4 * n, 4);
    const int kq = (k >> 2) & 3;
    const uint32_t lo = ((kq & 1) == 0) ? (nb & 0x0F0F0F0Fu) : ((nb >> 4) & 0x0F0F0F0Fu);
    const uint32_t cs = (kq == 0) ? (cr << 4) : (kq == 1) ? (cr << 2) : (kq == 2) ? cr : (cr >> 2);
    const uint32_t hi = cs & 0x30303030u;
    const uint32_t sg = cs & 0x20202020u;
    const uint32_t d4 = lo | hi | (sg * 6u);
    return static_cast<int8_t>(static_cast<uint8_t>(d4 >> (8 * (k & 3))));
}

// Exact ascending K-group SLM fold starting from +0.0f (preserves +0.0f when all partials are -0.0f).
inline float fold_ascending(const float *partials, int ng) noexcept {
    float tot = 0.0f;
    for (int q = 0; q < ng; ++q) tot = tot + partials[q];
    return tot;
}

inline float dpas16_step(float acc, const float w16[16], const float a16[16]) noexcept {
    float c = acc;
    for (int k = 0; k < 16; ++k) c = std::fmaf(a16[k], w16[k], c);
    return c;
}

inline float tail_mac(float acc, float a, float b) noexcept {
#ifdef INK_NO_FMA
    const float p = a * b;
    return acc + p;
#else
    return std::fmaf(a, b, acc);
#endif
}

inline void group_q8_m28_host(const uint8_t *wp, const uint16_t *pg, size_t ps, int mr, float *g_out) noexcept {
    for (int i = 0; i < mr * 16; ++i) g_out[i] = 0.0f;
    for (int j = 0; j < 8; ++j) {
        float c[8 * 16]{};
        for (int s = 0; s < 2; ++s) {
            float w_mat[16][16];
            for (int n = 0; n < 16; ++n)
                for (int k = 0; k < 16; ++k)
                    w_mat[n][k] = static_cast<float>(static_cast<int8_t>(wp[512 * j + 256 * s + 64 * (k / 4) + 4 * n + (k % 4)]));
            for (int p = 0; p < 3; ++p) {
                const uint16_t *pa = pg + p * ps + ((size_t)j * 2 + (size_t)s) * (size_t)mr * 16u;
                for (int t = 0; t < mr; ++t) {
                    float a16[16];
                    for (int k = 0; k < 16; ++k) a16[k] = bf16_to_f32(pa[t * 16 + k]);
                    for (int n = 0; n < 16; ++n)
                        c[t * 16 + n] = dpas16_step((s == 0 && p == 0) ? 0.0f : c[t * 16 + n], w_mat[n], a16);
                }
            }
        }
        for (int n = 0; n < 16; ++n) {
            uint16_t h = 0;
            std::memcpy(&h, wp + 4096 + 32 * j + 2 * n, 2);
            const float dj = fp16_to_f32_exact(h);
            for (int t = 0; t < mr; ++t) g_out[t * 16 + n] = std::fmaf(dj, c[t * 16 + n], g_out[t * 16 + n]);
        }
    }
}

inline void group_q6e_m28_host(const uint8_t *wp, const uint16_t *pg, size_t ps, int mr, float *g_out) noexcept {
    for (int i = 0; i < mr * 16; ++i) g_out[i] = 0.0f;
    for (int st = 0; st < 16; ++st) {
        float w_mat[16][16];
        for (int n = 0; n < 16; ++n)
            for (int k = 0; k < 16; ++k)
                w_mat[n][k] = static_cast<float>(static_cast<int8_t>(wp[256 * st + 64 * (k / 4) + 4 * n + (k % 4)]));
        float c[8 * 16]{};
        for (int p = 0; p < 3; ++p) {
            const uint16_t *pa = pg + p * ps + (size_t)st * (size_t)mr * 16u;
            for (int t = 0; t < mr; ++t) {
                float a16[16];
                for (int k = 0; k < 16; ++k) a16[k] = bf16_to_f32(pa[t * 16 + k]);
                for (int n = 0; n < 16; ++n)
                    c[t * 16 + n] = dpas16_step((p == 0) ? 0.0f : c[t * 16 + n], w_mat[n], a16);
            }
        }
        for (int n = 0; n < 16; ++n) {
            float ds = 0.0f;
            std::memcpy(&ds, wp + 4096 + 64 * st + 4 * n, 4);
            for (int t = 0; t < mr; ++t) g_out[t * 16 + n] = std::fmaf(ds, c[t * 16 + n], g_out[t * 16 + n]);
        }
    }
}

inline void group_q6c_m28_host(const uint8_t *wp, const uint8_t *dp, const uint16_t *pg, size_t ps, int mr,
                               float *g_out) noexcept {
    for (int i = 0; i < mr * 16; ++i) g_out[i] = 0.0f;
    float df[16];
    for (int n = 0; n < 16; ++n) {
        uint16_t h = 0;
        std::memcpy(&h, dp + 2 * n, 2);
        df[n] = fp16_to_f32_exact(h);
    }
    for (int st = 0; st < 16; ++st) {
        float w_mat[16][16];
        for (int n = 0; n < 16; ++n)
            for (int k = 0; k < 16; ++k) w_mat[n][k] = static_cast<float>(q6c_decode_code(wp, st, k, n));
        float c[8 * 16]{};
        for (int p = 0; p < 3; ++p) {
            const uint16_t *pa = pg + p * ps + (size_t)st * (size_t)mr * 16u;
            for (int t = 0; t < mr; ++t) {
                float a16[16];
                for (int k = 0; k < 16; ++k) a16[k] = bf16_to_f32(pa[t * 16 + k]);
                for (int n = 0; n < 16; ++n)
                    c[t * 16 + n] = dpas16_step((p == 0) ? 0.0f : c[t * 16 + n], w_mat[n], a16);
            }
        }
        for (int n = 0; n < 16; ++n) {
            const int8_t sc = static_cast<int8_t>(wp[Q6C_SC_OFF + 16 * st + n]);
            const float ds = df[n] * static_cast<float>(sc);
            for (int t = 0; t < mr; ++t) g_out[t * 16 + n] = std::fmaf(ds, c[t * 16 + n], g_out[t * 16 + n]);
        }
    }
}

inline void group_bf_m28_host(const uint8_t *wp, const uint16_t *pg, size_t ps, int mr, float *g_out) noexcept {
    for (int i = 0; i < mr * 16; ++i) g_out[i] = 0.0f;
    for (int j = 0; j < 8; ++j) {
        float c[8 * 16]{};
        for (int s = 0; s < 2; ++s) {
            float w_mat[16][16];
            for (int n = 0; n < 16; ++n)
                for (int k = 0; k < 16; ++k) {
                    uint16_t bh = 0;
                    const size_t off = (size_t)(1024 * j + 512 * s) + (size_t)(k / 2) * 64u + (size_t)n * 4u +
                                       (size_t)(k % 2) * 2u;
                    std::memcpy(&bh, wp + off, 2);
                    w_mat[n][k] = bf16_to_f32(bh);
                }
            for (int p = 0; p < 3; ++p) {
                const uint16_t *pa = pg + p * ps + ((size_t)j * 2 + (size_t)s) * (size_t)mr * 16u;
                for (int t = 0; t < mr; ++t) {
                    float a16[16];
                    for (int k = 0; k < 16; ++k) a16[k] = bf16_to_f32(pa[t * 16 + k]);
                    for (int n = 0; n < 16; ++n)
                        c[t * 16 + n] = dpas16_step((s == 0 && p == 0) ? 0.0f : c[t * 16 + n], w_mat[n], a16);
                }
            }
        }
        for (int t = 0; t < mr; ++t)
            for (int n = 0; n < 16; ++n) g_out[t * 16 + n] = std::fmaf(1.0f, c[t * 16 + n], g_out[t * 16 + n]);
    }
}

inline void split_m1_group_to_pe(const float *xp, uint16_t pe_out[3 * 256]) noexcept {
    for (int i = 0; i < 256; ++i) {
        uint16_t a = 0, b = 0, c = 0;
        split3_f32(xp[i], a, b, c);
        pe_out[0 * 256 + i] = a;
        pe_out[1 * 256 + i] = b;
        pe_out[2 * 256 + i] = c;
    }
}

inline void group_m1_host(int kind, bool has_q6c, const uint8_t *W, int rv, int ng, int r16, int gi,
                          const float *xp, float g_out[16]) noexcept {
    uint16_t pe[3 * 256];
    split_m1_group_to_pe(xp, pe);
    const size_t u = (size_t)r16 * (size_t)ng + (size_t)gi;
    if (kind == EK_BF) {
        group_bf_m28_host(W + u * TG_BF, pe, 256u, 1, g_out);
    } else if (kind == EK_Q6) {
        if (has_q6c) {
            const uint8_t *dp = W + (size_t)(rv >> 4) * (size_t)ng * Q6C_BODY + u * Q6C_DB;
            group_q6c_m28_host(W + u * Q6C_BODY, dp, pe, 256u, 1, g_out);
        } else {
            group_q6e_m28_host(W + u * TG_Q6E, pe, 256u, 1, g_out);
        }
    } else {
        group_q8_m28_host(W + u * TG_Q8, pe, 256u, 1, g_out);
    }
}

inline void apply_tail_rowblk_host(const EjG2Tail &tl, int r16, int mst, int ldy, const float *tot_mr16,
                                   float *y) noexcept {
    float a0[16], a1[16], a2[16], w0[16], w1[16], w2[16], w3[16];
    for (int n = 0; n < 16; ++n) {
        const size_t c = (size_t)r16 * 16u + (size_t)n;
        a0[n] = tl.si[3 * c + 0];
        a1[n] = tl.si[3 * c + 1];
        a2[n] = tl.si[3 * c + 2];
        w0[n] = tl.cv[4 * c + 0];
        w1[n] = tl.cv[4 * c + 1];
        w2[n] = tl.cv[4 * c + 2];
        w3[n] = tl.cv[4 * c + 3];
    }
    for (int t = 0; t < mst; ++t) {
        for (int n = 0; n < 16; ++n) {
            const float x3 = tot_mr16[t * 16 + n];
            float s = tail_mac(0.0f, a0[n], w0[n]);
            s = tail_mac(s, a1[n], w1[n]);
            s = tail_mac(s, a2[n], w2[n]);
            s = tail_mac(s, x3, w3[n]);
            const float o = (x3 + s) * tl.sc;
            y[(size_t)t * (size_t)ldy + (size_t)r16 * 16u + (size_t)n] = o;
            if (tl.res) {
                tl.fo[(size_t)t * (size_t)ldy + (size_t)r16 * 16u + (size_t)n] =
                    tl.res[(size_t)t * (size_t)ldy + (size_t)r16 * 16u + (size_t)n] + o;
            }
            float *sv = (t == mst - 1) ? tl.so : (tl.stok ? tl.stok + (size_t)t * tl.sst : nullptr);
            if (sv) {
                const size_t c = (size_t)r16 * 16u + (size_t)n;
                sv[3 * c + 0] = a1[n];
                sv[3 * c + 1] = a2[n];
                sv[3 * c + 2] = x3;
            }
            a0[n] = a1[n];
            a1[n] = a2[n];
            a2[n] = x3;
        }
    }
}

inline void eval_wo_g2_m1(const WoG2M1Plan &plan) noexcept {
    const int ng = plan.ng(), lsz = plan.local_size(), nrb = plan.nrb();
    for (int r16 = 0; r16 < nrb; ++r16) {
        float slm[NGM][16]{};
        for (int ti = 0; ti < lsz; ++ti) {
            const int g0 = 2 * ti, g1 = g0 + 1;
            group_m1_host(EK_Q8, false, plan.W(), plan.rows(), ng, r16, g0, plan.x() + (size_t)g0 * 256u, slm[g0]);
            if (g1 < ng)
                group_m1_host(EK_Q8, false, plan.W(), plan.rows(), ng, r16, g1, plan.x() + (size_t)g1 * 256u, slm[g1]);
        }
        float tot[16];
        for (int n = 0; n < 16; ++n) {
            float partials[NGM];
            for (int q = 0; q < ng; ++q) partials[q] = slm[q][n];
            tot[n] = fold_ascending(partials, ng);
        }
        if (plan.has_tail()) apply_tail_rowblk_host(plan.tail(), r16, 1, plan.rows(), tot, plan.y());
        else
            for (int n = 0; n < 16; ++n) plan.y()[(size_t)r16 * 16u + (size_t)n] = tot[n];
    }
}

inline void eval_ej_g2_m1(const EjG2M1Plan &plan) noexcept {
    const int ng = plan.ng(), lsz = plan.local_size();
    const bool has_q6c = plan.has_q6c();
    const EjG2Jobs &jb = plan.jobs();
    for (int w = 0; w < jb.nrb; ++w) {
        int jn = 0;
        for (int k = 1; k < JOBS_MAX; ++k)
            if (k < jb.nj && w >= jb.j[k].rb0) jn = k;
        const EjG2Job &J = jb.j[jn];
        const int rv = (J.lk >> 14) & 0x3fff;
        const int kj = (J.lk >> 28) & 3;
        const int r16 = w - J.rb0;
        const auto *x = static_cast<const float *>(J.in);

        float slm[NGM][16]{};
        for (int ti = 0; ti < lsz; ++ti) {
            const int g0 = 2 * ti, g1 = g0 + 1;
            group_m1_host(kj, has_q6c, J.W, rv, ng, r16, g0, x + (size_t)g0 * 256u, slm[g0]);
            if (g1 < ng) group_m1_host(kj, has_q6c, J.W, rv, ng, r16, g1, x + (size_t)g1 * 256u, slm[g1]);
        }
        const int valid = (rv - r16 * 16 < 16) ? 8 : 16;
        for (int n = 0; n < valid; ++n) {
            float partials[NGM];
            for (int q = 0; q < ng; ++q) partials[q] = slm[q][n];
            J.y[(size_t)r16 * 16u + (size_t)n] = fold_ascending(partials, ng);
        }
    }
}

inline void eval_wo_g2_m28(const WoG2M28Plan &plan) noexcept {
    const int mr = plan.mr(), ng = plan.ng(), lsz = plan.local_size(), nrb = plan.nrb(), mst = plan.mst(), ldy = plan.ldy();
    const size_t ps = (size_t)plan.cols() * (size_t)mr;
    for (int r16 = 0; r16 < nrb; ++r16) {
        float slm[NGM][8 * 16]{};
        for (int ti = 0; ti < lsz; ++ti) {
            const int g0 = 2 * ti, g1 = g0 + 1;
            group_q8_m28_host(plan.W() + ((size_t)r16 * ng + g0) * TG_Q8,
                              plan.P() + (size_t)g0 * 8u * 2u * (size_t)mr * 16u, ps, mr, slm[g0]);
            if (g1 < ng) {
                group_q8_m28_host(plan.W() + ((size_t)r16 * ng + g1) * TG_Q8,
                                  plan.P() + (size_t)g1 * 8u * 2u * (size_t)mr * 16u, ps, mr, slm[g1]);
            }
        }
        float tot[8 * 16]{};
        for (int t = 0; t < mst; ++t)
            for (int n = 0; n < 16; ++n) {
                float partials[NGM];
                for (int q = 0; q < ng; ++q) partials[q] = slm[q][t * 16 + n];
                tot[t * 16 + n] = fold_ascending(partials, ng);
            }
        if (plan.has_tail()) apply_tail_rowblk_host(plan.tail(), r16, mst, ldy, tot, plan.y());
        else {
            for (int t = 0; t < mst; ++t)
                for (int n = 0; n < 16; ++n) plan.y()[(size_t)t * (size_t)ldy + (size_t)r16 * 16u + (size_t)n] = tot[t * 16 + n];
        }
    }
}

inline void eval_ej_g2_m28(const EjG2M28Plan &plan) noexcept {
    const int mr = plan.mr(), ng = plan.ng(), lsz = plan.local_size(), mst = plan.mst(), cols = plan.cols();
    const bool has_q6c = plan.has_q6c();
    const EjG2Jobs &jb = plan.jobs();
    const size_t ps = (size_t)cols * (size_t)mr;
    for (int w = 0; w < jb.nrb; ++w) {
        int jn = 0;
        for (int k = 1; k < JOBS_MAX; ++k)
            if (k < jb.nj && w >= jb.j[k].rb0) jn = k;
        const EjG2Job &J = jb.j[jn];
        const int ldy = J.lk & 0x3fff;
        const int rv = (J.lk >> 14) & 0x3fff;
        const int kj = (J.lk >> 28) & 3;
        const int r16 = w - J.rb0;
        const auto *P = static_cast<const uint16_t *>(J.in);

        float slm[NGM][8 * 16]{};
        auto run_grp = [&](int gi) {
            const uint16_t *pg = P + (size_t)gi * 8u * 2u * (size_t)mr * 16u;
            const size_t u = (size_t)r16 * (size_t)ng + (size_t)gi;
            if (kj == EK_BF) group_bf_m28_host(J.W + u * TG_BF, pg, ps, mr, slm[gi]);
            else if (kj == EK_Q6) {
                if (has_q6c) {
                    const uint8_t *dp = J.W + (size_t)(rv >> 4) * (size_t)ng * Q6C_BODY + u * Q6C_DB;
                    group_q6c_m28_host(J.W + u * Q6C_BODY, dp, pg, ps, mr, slm[gi]);
                } else {
                    group_q6e_m28_host(J.W + u * TG_Q6E, pg, ps, mr, slm[gi]);
                }
            } else {
                group_q8_m28_host(J.W + u * TG_Q8, pg, ps, mr, slm[gi]);
            }
        };
        for (int ti = 0; ti < lsz; ++ti) {
            const int g0 = 2 * ti, g1 = g0 + 1;
            run_grp(g0);
            if (g1 < ng) run_grp(g1);
        }
        const int valid = (rv - r16 * 16 < 16) ? 8 : 16;
        for (int t = 0; t < mst; ++t) {
            for (int n = 0; n < valid; ++n) {
                float partials[NGM];
                for (int q = 0; q < ng; ++q) partials[q] = slm[q][t * 16 + n];
                J.y[(size_t)t * (size_t)ldy + (size_t)r16 * 16u + (size_t)n] = fold_ascending(partials, ng);
            }
        }
    }
}

} // namespace host_ref

// ---- Device ESIMD Kernels (pinned grf_size<128>, 0 B private, 0 B spill, 0-ULP bit-exact) ----------------------

#ifndef INK_XDR2_HOST_ONLY

namespace kdetail {

// Exact split3 of 16 FP32 inputs (identical instruction sequence to xd::XDGroupEJ::split16).
SYCL_ESIMD_FUNCTION inline void split16(es::simd<float, 16> x16, es::simd<uint32_t, 16> &a,
                                        es::simd<uint32_t, 16> &b, es::simd<uint32_t, 16> &c) {
    es::simd<uint32_t, 16> ux = x16.template bit_cast_view<uint32_t>();
    a = (ux + 0x7fffu + ((ux >> 16) & 1u)) >> 16;
    es::simd<uint32_t, 16> ah = a << 16;
    es::simd<float, 16> r1 = x16 - es::simd<float, 16>(ah.template bit_cast_view<float>());
    es::simd<uint32_t, 16> u1 = r1.template bit_cast_view<uint32_t>();
    b = (u1 + 0x7fffu + ((u1 >> 16) & 1u)) >> 16;
    es::simd<uint32_t, 16> bh = b << 16;
    es::simd<float, 16> r2 = r1 - es::simd<float, 16>(bh.template bit_cast_view<float>());
    es::simd<uint32_t, 16> u2 = r2.template bit_cast_view<uint32_t>();
    c = (u2 + 0x7fffu + ((u2 >> 16) & 1u)) >> 16;
}

// Convert one 512-byte Q8E/Q6E block's step S (0 or 1) into DPAS B operand (exact xd::XDGroupEJ "pairs").
template <int S>
SYCL_ESIMD_FUNCTION inline es::simd<sycl::ext::oneapi::bfloat16, 256>
pairs_from_blk(es::simd<uint32_t, 128> &cw_blk) {
    auto cb = cw_blk.template bit_cast_view<int8_t>();
    es::simd<uint32_t, 128> bq;
    auto bqw = bq.template bit_cast_view<uint16_t>();
#pragma unroll
    for (int kk = 0; kk < 8; ++kk) {
        const int o = 64 * (4 * S + kk / 2) + 2 * (kk % 2);
        es::simd<float, 16> f1 = cb.template select<16, 4>(o + 1);
        es::simd<float, 16> f0 = cb.template select<16, 4>(o);
        bq.template select<16, 1>(16 * kk) = f1.template bit_cast_view<uint32_t>();
        auto f0w = f0.template bit_cast_view<uint16_t>();
        bqw.template select<16, 2>(32 * kk) = f0w.template select<16, 2>(1);
    }
    return bq.template bit_cast_view<sycl::ext::oneapi::bfloat16>();
}

// Q6C step decode from a 2-step block (nw_blk: 64 u32 = 256 B; cr_blk: 32 u32 = 128 B). Exact match with q6c::Dec.
template <int S>
SYCL_ESIMD_FUNCTION inline es::simd<sycl::ext::oneapi::bfloat16, 256>
pairs_from_q6c_blk(es::simd<uint32_t, 64> &nw_blk, es::simd<uint32_t, 32> &cr_blk) {
    const es::simd<uint32_t, 16> n0 = nw_blk.template select<16, 1>(32 * S);
    const es::simd<uint32_t, 16> n1 = nw_blk.template select<16, 1>(32 * S + 16);
    const es::simd<uint32_t, 16> cr = cr_blk.template select<16, 1>(16 * S);
    es::simd<uint32_t, 64> d;
    d.template select<16, 1>(0) = q6c::codes4<0>(n0, cr);
    d.template select<16, 1>(16) = q6c::codes4<1>(n0, cr);
    d.template select<16, 1>(32) = q6c::codes4<2>(n1, cr);
    d.template select<16, 1>(48) = q6c::codes4<3>(n1, cr);
    es::simd<uint32_t, 128> bq = q6c::Dec::pairs(d);
    return bq.template bit_cast_view<sycl::ext::oneapi::bfloat16>();
}

// Three-part BF16 DPAS step (drops 16-GRF pinned zero via 2-arg ex::dpas<8, MR, float> when INIT=true).
template <int MR, bool INIT>
SYCL_ESIMD_FUNCTION inline void dpas3_step(es::simd<float, MR * 16> &c,
                                           const es::simd<sycl::ext::oneapi::bfloat16, 256> &B,
                                           es::simd<uint16_t, MR * 16> (&pa)[3]) {
    const es::simd<sycl::ext::oneapi::bfloat16, MR * 16> ab0 =
        pa[0].template bit_cast_view<sycl::ext::oneapi::bfloat16>();
    const es::simd<sycl::ext::oneapi::bfloat16, MR * 16> ab1 =
        pa[1].template bit_cast_view<sycl::ext::oneapi::bfloat16>();
    const es::simd<sycl::ext::oneapi::bfloat16, MR * 16> ab2 =
        pa[2].template bit_cast_view<sycl::ext::oneapi::bfloat16>();
    if constexpr (INIT) c = ex::dpas<8, MR, float>(B, ab0);
    else c = ex::dpas<8, MR, float, float>(c, B, ab0);
    c = ex::dpas<8, MR, float, float>(c, B, ab1);
    c = ex::dpas<8, MR, float, float>(c, B, ab2);
}

// ---- M=1 Group Compute (XS split inside, 1-block STRM_1 streaming, 0 B private, 0 B spill) ---------------------

SYCL_ESIMD_FUNCTION inline es::simd<float, 16> group_q8_m1(const uint8_t *wp, const float *xp) {
    constexpr auto al = es::properties{es::alignment<16>};
    es::simd<float, 256> xv;
    xv.template select<128, 1>(0) = es::block_load<float, 128>(xp, al);
    xv.template select<128, 1>(128) = es::block_load<float, 128>(xp + 128, al);
    es::simd<float, 16> g = 0.0f;

#pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        es::simd<uint32_t, 128> cw_j =
            es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * j), al);
        es::simd<uint16_t, 16> s16 =
            es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t *>(wp + 4096 + 32 * j), al);
        es::simd<float, 16> c;
        auto run_step = [&]<int S>() SYCL_ESIMD_FUNCTION {
            es::simd<uint32_t, 16> a0, a1, a2;
            split16(xv.template select<16, 1>(32 * j + 16 * S), a0, a1, a2);
            es::simd<uint16_t, 16> pa[3];
            pa[0] = a0; pa[1] = a1; pa[2] = a2;
            const es::simd<sycl::ext::oneapi::bfloat16, 256> B = pairs_from_blk<S>(cw_j);
            dpas3_step<1, S == 0>(c, B, pa);
        };
        run_step.template operator()<0>();
        run_step.template operator()<1>();
        const es::simd<float, 16> dj = es::simd<sycl::half, 16>(s16.template bit_cast_view<sycl::half>());
        g = esx::fma(dj, c, g);
    }
    return g;
}

SYCL_ESIMD_FUNCTION inline es::simd<float, 16> group_q6e_m1(const uint8_t *wp, const float *xp) {
    constexpr auto al = es::properties{es::alignment<16>};
    es::simd<float, 256> xv;
    xv.template select<128, 1>(0) = es::block_load<float, 128>(xp, al);
    xv.template select<128, 1>(128) = es::block_load<float, 128>(xp + 128, al);
    es::simd<float, 16> g = 0.0f;

#pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        es::simd<uint32_t, 128> cw_j =
            es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * j), al);
        es::simd<float, 32> s6_j =
            es::block_load<float, 32>(reinterpret_cast<const float *>(wp + 4096 + 128 * j), al);
        auto run_step = [&]<int S>() SYCL_ESIMD_FUNCTION {
            es::simd<uint32_t, 16> a0, a1, a2;
            split16(xv.template select<16, 1>(32 * j + 16 * S), a0, a1, a2);
            es::simd<uint16_t, 16> pa[3];
            pa[0] = a0; pa[1] = a1; pa[2] = a2;
            const es::simd<sycl::ext::oneapi::bfloat16, 256> B = pairs_from_blk<S>(cw_j);
            es::simd<float, 16> c;
            dpas3_step<1, true>(c, B, pa);
            const es::simd<float, 16> ds = s6_j.template select<16, 1>(16 * S);
            g = esx::fma(ds, c, g);
        };
        run_step.template operator()<0>();
        run_step.template operator()<1>();
    }
    return g;
}

SYCL_ESIMD_FUNCTION inline es::simd<float, 16> group_q6c_m1(const uint8_t *wp, const uint8_t *dp, const float *xp) {
    constexpr auto al = es::properties{es::alignment<16>};
    const es::simd<float, 16> df = q6c::Dec::base<q6c::CVT_INT>(dp);
    es::simd<float, 256> xv;
    xv.template select<128, 1>(0) = es::block_load<float, 128>(xp, al);
    xv.template select<128, 1>(128) = es::block_load<float, 128>(xp + 128, al);
    es::simd<float, 16> g = 0.0f;

#pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        es::simd<uint32_t, 64> nw_j =
            es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + Q6C_NIB_OFF + 256 * j), al);
        es::simd<uint32_t, 32> cr_j =
            es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t *>(wp + Q6C_CR_OFF + 128 * j), al);
        es::simd<uint32_t, 8> sw_j =
            es::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t *>(wp + Q6C_SC_OFF + 32 * j), al);
        auto sb = sw_j.template bit_cast_view<int8_t>();
        auto run_step = [&]<int S>() SYCL_ESIMD_FUNCTION {
            es::simd<uint32_t, 16> a0, a1, a2;
            split16(xv.template select<16, 1>(32 * j + 16 * S), a0, a1, a2);
            es::simd<uint16_t, 16> pa[3];
            pa[0] = a0; pa[1] = a1; pa[2] = a2;
            const es::simd<sycl::ext::oneapi::bfloat16, 256> B = pairs_from_q6c_blk<S>(nw_j, cr_j);
            es::simd<float, 16> c;
            dpas3_step<1, true>(c, B, pa);
            const es::simd<float, 16> scf = sb.template select<16, 1>(16 * S);
            const es::simd<float, 16> ds = df * scf;
            g = esx::fma(ds, c, g);
        };
        run_step.template operator()<0>();
        run_step.template operator()<1>();
    }
    return g;
}

SYCL_ESIMD_FUNCTION inline es::simd<float, 16> group_bf_m1(const uint8_t *wp, const float *xp) {
    constexpr auto al = es::properties{es::alignment<16>};
    es::simd<float, 256> xv;
    xv.template select<128, 1>(0) = es::block_load<float, 128>(xp, al);
    xv.template select<128, 1>(128) = es::block_load<float, 128>(xp + 128, al);
    es::simd<float, 16> g = 0.0f;

#pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        es::simd<float, 16> c;
        auto run_step = [&]<int S>() SYCL_ESIMD_FUNCTION {
            es::simd<uint32_t, 128> b_s =
                es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 1024 * j + 512 * S), al);
            es::simd<uint32_t, 16> a0, a1, a2;
            split16(xv.template select<16, 1>(32 * j + 16 * S), a0, a1, a2);
            es::simd<uint16_t, 16> pa[3];
            pa[0] = a0; pa[1] = a1; pa[2] = a2;
            const es::simd<sycl::ext::oneapi::bfloat16, 256> B =
                b_s.template bit_cast_view<sycl::ext::oneapi::bfloat16>();
            dpas3_step<1, S == 0>(c, B, pa);
        };
        run_step.template operator()<0>();
        run_step.template operator()<1>();
        g = esx::fma(es::simd<float, 16>(1.0f), c, g);
    }
    return g;
}

// ---- M=2..8 Group Compute (1-block STRM_1 + PA_STEP + 2-arg DPAS, ~68 GRFs @ MR=8 -> 0 B private, 0 B spill) ---

template <int MR>
SYCL_ESIMD_FUNCTION inline es::simd<float, MR * 16> group_q8_m28(const uint8_t *wp, const uint16_t *pg, size_t ps) {
    constexpr auto al = es::properties{es::alignment<16>};
    es::simd<float, MR * 16> g = 0.0f;

#pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        es::simd<uint32_t, 128> cw_j =
            es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * j), al);
        es::simd<uint16_t, 16> s16 =
            es::block_load<uint16_t, 16>(reinterpret_cast<const uint16_t *>(wp + 4096 + 32 * j), al);
        es::simd<float, MR * 16> c;
        auto run_step = [&]<int S>() SYCL_ESIMD_FUNCTION {
            es::simd<uint16_t, MR * 16> pa_s[3];
#pragma unroll
            for (int p = 0; p < 3; ++p)
                pa_s[p] = es::block_load<uint16_t, MR * 16>(pg + p * ps + ((size_t)j * 2 + S) * MR * 16, al);
            const es::simd<sycl::ext::oneapi::bfloat16, 256> B = pairs_from_blk<S>(cw_j);
            dpas3_step<MR, S == 0>(c, B, pa_s);
        };
        run_step.template operator()<0>();
        run_step.template operator()<1>();
        const es::simd<float, 16> dj = es::simd<sycl::half, 16>(s16.template bit_cast_view<sycl::half>());
#pragma unroll
        for (int t = 0; t < MR; ++t)
            g.template select<16, 1>(16 * t) = esx::fma(dj, es::simd<float, 16>(c.template select<16, 1>(16 * t)),
                                                        es::simd<float, 16>(g.template select<16, 1>(16 * t)));
    }
    return g;
}

template <int MR>
SYCL_ESIMD_FUNCTION inline es::simd<float, MR * 16> group_q6e_m28(const uint8_t *wp, const uint16_t *pg, size_t ps) {
    constexpr auto al = es::properties{es::alignment<16>};
    es::simd<float, MR * 16> g = 0.0f;

#pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        es::simd<uint32_t, 128> cw_j =
            es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 512 * j), al);
        es::simd<float, 32> s6_j =
            es::block_load<float, 32>(reinterpret_cast<const float *>(wp + 4096 + 128 * j), al);
        auto run_step = [&]<int S>() SYCL_ESIMD_FUNCTION {
            es::simd<uint16_t, MR * 16> pa_s[3];
#pragma unroll
            for (int p = 0; p < 3; ++p)
                pa_s[p] = es::block_load<uint16_t, MR * 16>(pg + p * ps + ((size_t)j * 2 + S) * MR * 16, al);
            const es::simd<sycl::ext::oneapi::bfloat16, 256> B = pairs_from_blk<S>(cw_j);
            es::simd<float, MR * 16> c;
            dpas3_step<MR, true>(c, B, pa_s);
            const es::simd<float, 16> ds = s6_j.template select<16, 1>(16 * S);
#pragma unroll
            for (int t = 0; t < MR; ++t)
                g.template select<16, 1>(16 * t) = esx::fma(ds, es::simd<float, 16>(c.template select<16, 1>(16 * t)),
                                                            es::simd<float, 16>(g.template select<16, 1>(16 * t)));
        };
        run_step.template operator()<0>();
        run_step.template operator()<1>();
    }
    return g;
}

template <int MR>
SYCL_ESIMD_FUNCTION inline es::simd<float, MR * 16> group_q6c_m28(const uint8_t *wp, const uint8_t *dp,
                                                                  const uint16_t *pg, size_t ps) {
    constexpr auto al = es::properties{es::alignment<16>};
    const es::simd<float, 16> df = q6c::Dec::base<q6c::CVT_INT>(dp);
    es::simd<float, MR * 16> g = 0.0f;

#pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        es::simd<uint32_t, 64> nw_j =
            es::block_load<uint32_t, 64>(reinterpret_cast<const uint32_t *>(wp + Q6C_NIB_OFF + 256 * j), al);
        es::simd<uint32_t, 32> cr_j =
            es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t *>(wp + Q6C_CR_OFF + 128 * j), al);
        es::simd<uint32_t, 8> sw_j =
            es::block_load<uint32_t, 8>(reinterpret_cast<const uint32_t *>(wp + Q6C_SC_OFF + 32 * j), al);
        auto sb = sw_j.template bit_cast_view<int8_t>();
        auto run_step = [&]<int S>() SYCL_ESIMD_FUNCTION {
            es::simd<uint16_t, MR * 16> pa_s[3];
#pragma unroll
            for (int p = 0; p < 3; ++p)
                pa_s[p] = es::block_load<uint16_t, MR * 16>(pg + p * ps + ((size_t)j * 2 + S) * MR * 16, al);
            const es::simd<sycl::ext::oneapi::bfloat16, 256> B = pairs_from_q6c_blk<S>(nw_j, cr_j);
            es::simd<float, MR * 16> c;
            dpas3_step<MR, true>(c, B, pa_s);
            const es::simd<float, 16> scf = sb.template select<16, 1>(16 * S);
            const es::simd<float, 16> ds = df * scf;
#pragma unroll
            for (int t = 0; t < MR; ++t)
                g.template select<16, 1>(16 * t) = esx::fma(ds, es::simd<float, 16>(c.template select<16, 1>(16 * t)),
                                                            es::simd<float, 16>(g.template select<16, 1>(16 * t)));
        };
        run_step.template operator()<0>();
        run_step.template operator()<1>();
    }
    return g;
}

template <int MR>
SYCL_ESIMD_FUNCTION inline es::simd<float, MR * 16> group_bf_m28(const uint8_t *wp, const uint16_t *pg, size_t ps) {
    constexpr auto al = es::properties{es::alignment<16>};
    es::simd<float, MR * 16> g = 0.0f;

#pragma unroll 1
    for (int j = 0; j < 8; ++j) {
        es::simd<float, MR * 16> c;
        auto run_step = [&]<int S>() SYCL_ESIMD_FUNCTION {
            es::simd<uint16_t, MR * 16> pa_s[3];
#pragma unroll
            for (int p = 0; p < 3; ++p)
                pa_s[p] = es::block_load<uint16_t, MR * 16>(pg + p * ps + ((size_t)j * 2 + S) * MR * 16, al);
            es::simd<uint32_t, 128> b_s =
                es::block_load<uint32_t, 128>(reinterpret_cast<const uint32_t *>(wp + 1024 * j + 512 * S), al);
            const es::simd<sycl::ext::oneapi::bfloat16, 256> B =
                b_s.template bit_cast_view<sycl::ext::oneapi::bfloat16>();
            dpas3_step<MR, S == 0>(c, B, pa_s);
        };
        run_step.template operator()<0>();
        run_step.template operator()<1>();
#pragma unroll
        for (int t = 0; t < MR; ++t)
            g.template select<16, 1>(16 * t) =
                esx::fma(es::simd<float, 16>(1.0f), es::simd<float, 16>(c.template select<16, 1>(16 * t)),
                         es::simd<float, 16>(g.template select<16, 1>(16 * t)));
    }
    return g;
}

// ---- Transposed SLM Fold & Tail Helpers (exact ascending q=0..ng-1 from +0.0f) ---------------------------------

SYCL_ESIMD_FUNCTION inline es::simd<float, 16> fold_row_transposed(int ng, int t) {
    const uint32_t base = (uint32_t)(t * NGM * 64);
    es::simd<float, 16> tot = 0.0f;
    if (ng == NGM) {
        es::simd<float, NGM * 16> sv;
        sv.template select<128, 1>(0) = es::slm_block_load<float, 128>(base);
        sv.template select<64, 1>(128) = es::slm_block_load<float, 64>(base + 512u);
#pragma unroll
        for (int q = 0; q < NGM; ++q) tot = tot + sv.template select<16, 1>(16 * q);
    } else if (ng == 9) {
        es::simd<float, 128> sv0 = es::slm_block_load<float, 128>(base);
        es::simd<float, 16> sv1 = es::slm_block_load<float, 16>(base + 512u);
#pragma unroll
        for (int q = 0; q < 8; ++q) tot = tot + sv0.template select<16, 1>(16 * q);
        tot = tot + sv1;
    } else if (ng == 6) {
        es::simd<float, 64> sv0 = es::slm_block_load<float, 64>(base);
        es::simd<float, 32> sv1 = es::slm_block_load<float, 32>(base + 256u);
#pragma unroll
        for (int q = 0; q < 4; ++q) tot = tot + sv0.template select<16, 1>(16 * q);
        tot = tot + sv1.template select<16, 1>(0);
        tot = tot + sv1.template select<16, 1>(16);
    } else if (ng == 3) {
        es::simd<float, 32> sv0 = es::slm_block_load<float, 32>(base);
        es::simd<float, 16> sv1 = es::slm_block_load<float, 16>(base + 128u);
        tot = tot + sv0.template select<16, 1>(0);
        tot = tot + sv0.template select<16, 1>(16);
        tot = tot + sv1;
    } else {
        for (int q = 0; q < ng; ++q) tot = tot + es::slm_block_load<float, 16>(base + (uint32_t)(q * 64));
    }
    return tot;
}

template <int MR>
SYCL_ESIMD_FUNCTION inline void store_slm_transposed(int gi, int mst, es::simd<float, MR * 16> &g) {
#pragma unroll
    for (int t = 0; t < MR; ++t) {
        if (t < mst) {
            es::simd<float, 16> gt = g.template select<16, 1>(16 * t);
            es::slm_block_store<float, 16>((uint32_t)((t * NGM + gi) * 64), gt);
        }
    }
}

template <int MR, bool ALLOW_HALF>
SYCL_ESIMD_FUNCTION inline void reduce_and_store_m28(int ti, int ng_thr, int ng, int r16, int rv, int mst, int ldy,
                                                     float *y) {
    es::barrier();
    const bool half = ALLOW_HALF ? (rv - r16 * 16 < 16) : false;
    for (int t = ti; t < mst; t += ng_thr) {
        es::simd<float, 16> tot = fold_row_transposed(ng, t);
        if (half) es::block_store<float, 8>(y + (size_t)t * ldy + r16 * 16, tot.template select<8, 1>(0));
        else es::block_store<float, 16>(y + (size_t)t * ldy + r16 * 16, tot);
    }
}

// Under INK_NO_FMA, XORing the rounded product `p` with opaque runtime zero `zmask = (uint32_t)(tl.sc < -1e30f)`
// prevents IGC/VC from contracting `acc + (a * b)` into a hardware `mad` instruction (Ledger Lesson 17).
SYCL_ESIMD_FUNCTION inline es::simd<float, 16> mac16_tail(const es::simd<float, 16> &acc,
                                                          const es::simd<float, 16> &a,
                                                          const es::simd<float, 16> &b,
                                                          uint32_t zmask) {
#ifdef INK_NO_FMA
    es::simd<float, 16> p = a * b;
    es::simd<uint32_t, 16> pb = es::simd<uint32_t, 16>(p.template bit_cast_view<uint32_t>()) ^ zmask;
    const es::simd<float, 16> p_rnd = pb.template bit_cast_view<float>();
    return es::simd<float, 16>(acc + p_rnd);
#else
    (void)zmask;
    return es::simd<float, 16>(esx::fma(a, b, acc));
#endif
}

template <int MR>
SYCL_ESIMD_FUNCTION inline void prefetch_tail_rowblk(const EjG2Tail &tl, int r16, int mst, int ldy) {
    constexpr auto pf = es::properties{es::cache_hint_L1<es::cache_hint::cached>,
                                       es::cache_hint_L2<es::cache_hint::cached>};
    es::prefetch<float, 64>(tl.cv + (size_t)r16 * 64, pf);
    es::prefetch<float, 32>(tl.si + (size_t)r16 * 48, pf);
    es::prefetch<float, 16>(tl.si + (size_t)r16 * 48 + 32, pf);
    if (tl.res) {
        if constexpr (MR == 1) {
            es::prefetch<float, 16>(tl.res + (size_t)r16 * 16, pf);
        } else {
#pragma unroll
            for (int t = 0; t < MR; ++t)
                if (t < mst) es::prefetch<float, 16>(tl.res + (size_t)t * ldy + r16 * 16, pf);
        }
    }
}

SYCL_ESIMD_FUNCTION inline void gather_tail_state(const EjG2Tail &tl, int r16,
                                                  es::simd<float, 16> &s0, es::simd<float, 16> &s1,
                                                  es::simd<float, 16> &s2, es::simd<float, 16> &w0,
                                                  es::simd<float, 16> &w1, es::simd<float, 16> &w2,
                                                  es::simd<float, 16> &w3) {
    const es::simd<uint32_t, 16> o3(0u, 12u), o4(0u, 16u);
    const float *sp = tl.si + (size_t)r16 * 48, *tp = tl.cv + (size_t)r16 * 64;
    s0 = es::gather<float, 16>(sp, o3);
    s1 = es::gather<float, 16>(sp, o3 + 4u);
    s2 = es::gather<float, 16>(sp, o3 + 8u);
    w0 = es::gather<float, 16>(tp, o4);
    w1 = es::gather<float, 16>(tp, o4 + 4u);
    w2 = es::gather<float, 16>(tp, o4 + 8u);
    w3 = es::gather<float, 16>(tp, o4 + 12u);
}

SYCL_ESIMD_FUNCTION inline void exec_tail_m1(const EjG2Tail &tl, int r16, int ng,
                                             const es::simd<float, 16> &s0, const es::simd<float, 16> &s1,
                                             const es::simd<float, 16> &s2, const es::simd<float, 16> &w0,
                                             const es::simd<float, 16> &w1, const es::simd<float, 16> &w2,
                                             const es::simd<float, 16> &w3, const es::simd<float, 16> &rv, float *y) {
    const uint32_t zmask = (uint32_t)(tl.sc < -1e30f);
    const es::simd<float, 16> tot = fold_row_transposed(ng, 0);
    es::simd<float, 16> s = mac16_tail(es::simd<float, 16>(0.0f), s0, w0, zmask);
    s = mac16_tail(s, s1, w1, zmask);
    s = mac16_tail(s, s2, w2, zmask);
    s = mac16_tail(s, tot, w3, zmask);
    es::simd<float, 16> o = (tot + s) * tl.sc;
    es::block_store<float, 16>(y + (size_t)r16 * 16, o);
    if (tl.res) {
        es::simd<uint32_t, 16> ob = es::simd<uint32_t, 16>(o.template bit_cast_view<uint32_t>()) ^ zmask;
        const es::simd<float, 16> o_rnd = ob.template bit_cast_view<float>();
        es::block_store<float, 16>(tl.fo + (size_t)r16 * 16, rv + o_rnd);
    }
    float *sp = tl.so + (size_t)r16 * 48;
    const es::simd<uint32_t, 16> o3(0u, 12u);
    es::scatter<float, 16>(sp, o3, s1);
    es::scatter<float, 16>(sp, o3 + 4u, s2);
    es::scatter<float, 16>(sp, o3 + 8u, tot);
}

SYCL_ESIMD_FUNCTION inline void exec_tail_m28(const EjG2Tail &tl, int r16, int ng, int mst, int ldy,
                                              es::simd<float, 16> a0, es::simd<float, 16> a1, es::simd<float, 16> a2,
                                              const es::simd<float, 16> &w0, const es::simd<float, 16> &w1,
                                              const es::simd<float, 16> &w2, const es::simd<float, 16> &w3, float *y) {
    constexpr auto al = es::properties{es::alignment<16>};
    const uint32_t zmask = (uint32_t)(tl.sc < -1e30f);
    const es::simd<uint32_t, 16> o3(0u, 12u);

#pragma unroll 1
    for (int t = 0; t < mst; ++t) {
        const es::simd<float, 16> x3 = fold_row_transposed(ng, t);
        es::simd<float, 16> s = mac16_tail(es::simd<float, 16>(0.0f), a0, w0, zmask);
        s = mac16_tail(s, a1, w1, zmask);
        s = mac16_tail(s, a2, w2, zmask);
        s = mac16_tail(s, x3, w3, zmask);
        es::simd<float, 16> o = (x3 + s) * tl.sc;
        es::block_store<float, 16>(y + (size_t)t * ldy + r16 * 16, o);
        if (tl.res) {
            es::simd<uint32_t, 16> ob = es::simd<uint32_t, 16>(o.template bit_cast_view<uint32_t>()) ^ zmask;
            const es::simd<float, 16> o_rnd = ob.template bit_cast_view<float>();
            const es::simd<float, 16> rv16 = es::block_load<float, 16>(tl.res + (size_t)t * ldy + r16 * 16, al);
            es::block_store<float, 16>(tl.fo + (size_t)t * ldy + r16 * 16, rv16 + o_rnd);
        }
        float *sv = (t == mst - 1) ? tl.so : (tl.stok ? tl.stok + (size_t)t * tl.sst : nullptr);
        if (sv) {
            sv += (size_t)r16 * 48;
            es::scatter<float, 16>(sv, o3, a1);
            es::scatter<float, 16>(sv, o3 + 4u, a2);
            es::scatter<float, 16>(sv, o3 + 8u, x3);
        }
        a0 = a1;
        a1 = a2;
        a2 = x3;
    }
}

} // namespace kdetail

// ---- Kernel 1: XWoG2M1<TAIL> (M=1 Q8E Attention-Output, G2 K-group folding, grf_size<128>) ---------------------

template <bool TAIL = false>
struct XWoG2M1 {
    const uint8_t *W;
    const float *x;
    float *y;
    int ng;
    [[no_unique_address]] std::conditional_t<TAIL, EjG2Tail, EjG2None> tl;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        constexpr auto al = es::properties{es::alignment<16>};
        es::slm_init<NGM * 16 * 4>();
        const int ti = (int)it.get_local_id(0);
        const int r16 = (int)it.get_group(0);

        if constexpr (TAIL) {
            if (ti == 0) kdetail::prefetch_tail_rowblk<1>(tl, r16, 1, 0);
        }

        const int g0_idx = 2 * ti;
        const int g1_idx = g0_idx + 1;
        const es::simd<float, 16> g0 =
            kdetail::group_q8_m1(W + ((size_t)r16 * ng + g0_idx) * TG_Q8, x + (size_t)g0_idx * 256);
        es::slm_block_store<float, 16>((uint32_t)(g0_idx * 64), g0);
        if (g1_idx < ng) {
            const es::simd<float, 16> g1 =
                kdetail::group_q8_m1(W + ((size_t)r16 * ng + g1_idx) * TG_Q8, x + (size_t)g1_idx * 256);
            es::slm_block_store<float, 16>((uint32_t)(g1_idx * 64), g1);
        }

        es::simd<float, 16> s0, s1, s2, w0, w1, w2, w3, rv;
        if constexpr (TAIL) {
            if (ti == 0) {
                kdetail::gather_tail_state(tl, r16, s0, s1, s2, w0, w1, w2, w3);
                if (tl.res) rv = es::block_load<float, 16>(tl.res + (size_t)r16 * 16, al);
            }
        }
        es::barrier();

        if (ti == 0) {
            if constexpr (TAIL) {
                kdetail::exec_tail_m1(tl, r16, ng, s0, s1, s2, w0, w1, w2, w3, rv, y);
            } else {
                const es::simd<float, 16> tot = kdetail::fold_row_transposed(ng, 0);
                es::block_store<float, 16>(y + (size_t)r16 * 16, tot);
            }
        }
    }
};

static_assert(sizeof(XWoG2M1<false>) == 32 && sizeof(XWoG2M1<true>) == 96,
              "XWoG2M1 functor sizes must remain 32 B / 96 B");

template <bool TAIL = false>
inline sycl::event launch_wo_g2_m1(sycl::queue &q, const WoG2M1Plan &plan) {
    if (plan.has_tail() != TAIL)
        throw std::invalid_argument("xdr2::launch_wo_g2_m1: plan tail mismatch");
    XWoG2M1<TAIL> fn{plan.W(), plan.x(), plan.y(), plan.ng(), {}};
    if constexpr (TAIL) fn.tl = plan.tail();
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(plan.threads()), sycl::range<1>((size_t)plan.local_size())),
                          fn);
}

// ---- Kernel 2: XDenseG2M1<HAS_Q6C> (Multi-Job M=1 Attention-Input, G2 K-group folding, grf_size<128>) ----------

template <bool HAS_Q6C = false>
struct XDenseG2M1 {
    EjG2Jobs jb;
    int cols;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<NGM * 16 * 4>();
        const int ng = cols / COLS_BLK;
        const int ti = (int)it.get_local_id(0);
        const int w = (int)it.get_group(0);

        const uint8_t *jW = jb.j[0].W;
        const void *jin = jb.j[0].in;
        float *jy = jb.j[0].y;
        int jlk = jb.j[0].lk, jrb0 = jb.j[0].rb0;
#pragma unroll
        for (int k = 1; k < JOBS_MAX; ++k) {
            if (k < jb.nj && w >= jb.j[k].rb0) {
                jW = jb.j[k].W;
                jin = jb.j[k].in;
                jy = jb.j[k].y;
                jlk = jb.j[k].lk;
                jrb0 = jb.j[k].rb0;
            }
        }

        const int rv = (jlk >> 14) & 0x3fff;
        const int kj = (jlk >> 28) & 3;
        const int r16 = w - jrb0;
        const float *x = static_cast<const float *>(jin);

        const int g_end = (2 * ti + 2 < ng) ? (2 * ti + 2) : ng;
#pragma unroll 1
        for (int gi = 2 * ti; gi < g_end; ++gi) {
            const size_t u = (size_t)r16 * (size_t)ng + (size_t)gi;
            const float *xp = x + (size_t)gi * 256u;
            es::simd<float, 16> g;
            if (kj == EK_BF) {
                g = kdetail::group_bf_m1(jW + u * TG_BF, xp);
            } else if (kj == EK_Q6) {
                if constexpr (HAS_Q6C) {
                    const size_t db_base = (size_t)(rv >> 4) * (size_t)ng * Q6C_BODY;
                    g = kdetail::group_q6c_m1(jW + u * Q6C_BODY, jW + db_base + u * Q6C_DB, xp);
                } else {
                    g = kdetail::group_q6e_m1(jW + u * TG_Q6E, xp);
                }
            } else {
                g = kdetail::group_q8_m1(jW + u * TG_Q8, xp);
            }
            es::slm_block_store<float, 16>((uint32_t)(gi * 64), g);
        }

        es::barrier();
        if (ti == 0) {
            es::simd<float, 16> tot = kdetail::fold_row_transposed(ng, 0);
            if (rv - r16 * 16 < 16) es::block_store<float, 8>(jy + (size_t)r16 * 16, tot.template select<8, 1>(0));
            else es::block_store<float, 16>(jy + (size_t)r16 * 16, tot);
        }
    }
};

static_assert(sizeof(XDenseG2M1<false>) == 272 && sizeof(XDenseG2M1<true>) == 272,
              "XDenseG2M1 functor must remain 272 bytes");

template <bool HAS_Q6C = false>
inline sycl::event launch_ej_g2_m1(sycl::queue &q, const EjG2M1Plan &plan) {
    if (plan.has_q6c() != HAS_Q6C)
        throw std::invalid_argument("xdr2::launch_ej_g2_m1: plan has_q6c mismatch");
    XDenseG2M1<HAS_Q6C> fn{plan.jobs(), plan.cols()};
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(plan.threads()), sycl::range<1>((size_t)plan.local_size())),
                          fn);
}

// ---- Kernel 3: XWoG2M28<MR, TAIL> (M=2..8 Q8E Attention-Output, G2 K-group folding, grf_size<128>) -------------

template <int MR, bool TAIL = false>
struct XWoG2M28 {
    static_assert(MR == 2 || MR == 4 || MR == 8, "XWoG2M28: power-of-two MR in {2, 4, 8}");

    const uint8_t *W;
    const uint16_t *P;
    float *y;
    int ng;
    int ldy;
    int mst;
    [[no_unique_address]] std::conditional_t<TAIL, EjG2Tail, EjG2None> tl;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<NGM * MR * 16 * 4>();
        const int ti = (int)it.get_local_id(0);
        const int r16 = (int)it.get_group(0);
        const int ng_thr = (ng + 1) >> 1;
        const size_t ps = (size_t)ng * (size_t)COLS_BLK * (size_t)MR;

        if constexpr (TAIL) {
            if (ti == 0) kdetail::prefetch_tail_rowblk<MR>(tl, r16, mst, ldy);
        }

        const int g_end = (2 * ti + 2 < ng) ? (2 * ti + 2) : ng;
#pragma unroll 1
        for (int gi = 2 * ti; gi < g_end; ++gi) {
            const uint16_t *pg = P + (size_t)gi * 8u * 2u * (size_t)MR * 16u;
            es::simd<float, MR * 16> g = kdetail::group_q8_m28<MR>(W + ((size_t)r16 * ng + gi) * TG_Q8, pg, ps);
            kdetail::store_slm_transposed<MR>(gi, mst, g);
        }

        if constexpr (TAIL) {
            es::simd<float, 16> s0, s1, s2, w0, w1, w2, w3;
            if (ti == 0) kdetail::gather_tail_state(tl, r16, s0, s1, s2, w0, w1, w2, w3);
            es::barrier();
            if (ti == 0) kdetail::exec_tail_m28(tl, r16, ng, mst, ldy, s0, s1, s2, w0, w1, w2, w3, y);
        } else {
            kdetail::reduce_and_store_m28<MR, false>(ti, ng_thr, ng, r16, 16, mst, ldy, y);
        }
    }
};

static_assert(sizeof(XWoG2M28<8, false>) == 40 && sizeof(XWoG2M28<8, true>) == 104,
              "XWoG2M28 functor sizes must remain 40 B / 104 B");

template <int MR, bool TAIL = false>
inline sycl::event launch_wo_g2_m28(sycl::queue &q, const WoG2M28Plan &plan) {
    if (plan.mr() != MR || plan.has_tail() != TAIL)
        throw std::invalid_argument("xdr2::launch_wo_g2_m28: plan mr/tail mismatch");
    XWoG2M28<MR, TAIL> fn{plan.W(), plan.P(), plan.y(), plan.ng(), plan.ldy(), plan.mst(), {}};
    if constexpr (TAIL) fn.tl = plan.tail();
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(plan.threads()), sycl::range<1>((size_t)plan.local_size())),
                          fn);
}

// ---- Kernel 4: XDenseG2M28<MR, HAS_Q6C> (Multi-Job M=2..8 Attention-Input, G2 K-group folding, grf_size<128>) --

template <int MR, bool HAS_Q6C = false>
struct XDenseG2M28 {
    static_assert(MR == 2 || MR == 4 || MR == 8, "XDenseG2M28: power-of-two MR in {2, 4, 8}");

    EjG2Jobs jb;
    int cm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<NGM * MR * 16 * 4>();
        const int cols = cm & 0xffff, mst = cm >> 16;
        const int ng = cols / COLS_BLK;
        const int ng_thr = (ng + 1) >> 1;
        const int ti = (int)it.get_local_id(0);
        const int w = (int)it.get_group(0);

        const uint8_t *jW = jb.j[0].W;
        const void *jin = jb.j[0].in;
        float *jy = jb.j[0].y;
        int jlk = jb.j[0].lk, jrb0 = jb.j[0].rb0;
#pragma unroll
        for (int k = 1; k < JOBS_MAX; ++k) {
            if (k < jb.nj && w >= jb.j[k].rb0) {
                jW = jb.j[k].W;
                jin = jb.j[k].in;
                jy = jb.j[k].y;
                jlk = jb.j[k].lk;
                jrb0 = jb.j[k].rb0;
            }
        }

        const int ldy = jlk & 0x3fff;
        const int rv = (jlk >> 14) & 0x3fff;
        const int kj = (jlk >> 28) & 3;
        const int r16 = w - jrb0;
        const size_t ps = (size_t)cols * (size_t)MR;
        const uint16_t *P = static_cast<const uint16_t *>(jin);

        const int g_end = (2 * ti + 2 < ng) ? (2 * ti + 2) : ng;
#pragma unroll 1
        for (int gi = 2 * ti; gi < g_end; ++gi) {
            const uint16_t *pg = P + (size_t)gi * 8u * 2u * (size_t)MR * 16u;
            const size_t u = (size_t)r16 * (size_t)ng + (size_t)gi;
            es::simd<float, MR * 16> g;
            if (kj == EK_BF) {
                g = kdetail::group_bf_m28<MR>(jW + u * TG_BF, pg, ps);
            } else if (kj == EK_Q6) {
                if constexpr (HAS_Q6C) {
                    const size_t db_base = (size_t)(rv >> 4) * (size_t)ng * Q6C_BODY;
                    g = kdetail::group_q6c_m28<MR>(jW + u * Q6C_BODY, jW + db_base + u * Q6C_DB, pg, ps);
                } else {
                    g = kdetail::group_q6e_m28<MR>(jW + u * TG_Q6E, pg, ps);
                }
            } else {
                g = kdetail::group_q8_m28<MR>(jW + u * TG_Q8, pg, ps);
            }
            kdetail::store_slm_transposed<MR>(gi, mst, g);
        }

        kdetail::reduce_and_store_m28<MR, true>(ti, ng_thr, ng, r16, rv, mst, ldy, jy);
    }
};

static_assert(sizeof(XDenseG2M28<8, false>) == 272 && sizeof(XDenseG2M28<8, true>) == 272,
              "XDenseG2M28 functor must remain 272 bytes");

template <int MR, bool HAS_Q6C = false>
inline sycl::event launch_ej_g2_m28(sycl::queue &q, const EjG2M28Plan &plan) {
    if (plan.mr() != MR || plan.has_q6c() != HAS_Q6C)
        throw std::invalid_argument("xdr2::launch_ej_g2_m28: plan mr/has_q6c mismatch");
    XDenseG2M28<MR, HAS_Q6C> fn{plan.jobs(), plan.cm()};
    return q.parallel_for(sycl::nd_range<1>(sycl::range<1>(plan.threads()), sycl::range<1>((size_t)plan.local_size())),
                          fn);
}

#endif // INK_XDR2_HOST_ONLY

} // namespace ink::xdr2
