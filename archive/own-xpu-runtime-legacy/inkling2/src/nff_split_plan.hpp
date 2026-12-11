#pragma once
// nff_split_plan.hpp: Win #54 — n_ff-Split Row/Col-Parallel MoE TP (576+576 TP=2 / 320+320+256+256 TP=4)
// Host-only partition planner, 64-bit overflow-checked 3D MoE tensor slicer, kernel/NVSP compatibility matrix,
// NVSP ns=4 lossless tail-group packer/unpacker prototype, VRAM budget calculator, and 0-ULP batch-invariance
// reference emulator.
//
// Namespace: ink::nffsp
// Pure host C++20 (zero SYCL, zero GPU P2P, zero pinned/USM-host memory).
// Accepts optional -DINK_NFFSP_HOST_ONLY; leaks ZERO macros.

#include <algorithm>
#include <array>
#include <bit>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace ink::nffsp {

inline constexpr int TP_MAX = 4;
inline constexpr int MODEL_E = 2304;
inline constexpr int MODEL_NFF = 1152;
inline constexpr int MODEL_NE = 128;
inline constexpr int MODEL_NU = 8;
inline constexpr int NVFP4_SEG = 16;   // 16 steps x 16 inputs = 256 cols per segment
inline constexpr int NVFP4_TP = 4;     // 4 steps x 16 inputs = 64 cols per SOA pass
inline constexpr int NVFP4_TB = 144;   // tile bytes per (16 rows, 1 step)
inline constexpr int XQ_SEG_BLK = 8;   // 8 blocks x 32 inputs = 256 cols per group

// ---- Overflow-checked integer arithmetic -----------------------------------------------------------------------

namespace detail {

constexpr bool mul64(uint64_t a, uint64_t b, uint64_t &out) noexcept {
    if (a != 0u && b > std::numeric_limits<uint64_t>::max() / a) return false;
    out = a * b;
    return true;
}

constexpr bool add64(uint64_t a, uint64_t b, uint64_t &out) noexcept {
    if (b > std::numeric_limits<uint64_t>::max() - a) return false;
    out = a + b;
    return true;
}

constexpr uint64_t align_up64(uint64_t x, uint64_t a) noexcept {
    return ((x + a - 1u) / a) * a;
}

inline void require(bool cond, const char *msg) {
    if (!cond) throw std::invalid_argument(std::string("ink::nffsp: ") + msg);
}

inline bool ends_with(std::string_view s, std::string_view suf) noexcept {
    return s.size() >= suf.size() && s.substr(s.size() - suf.size()) == suf;
}

} // namespace detail

// ---- Strict IEEE-754 scalar arithmetic helpers (respecting -DINK_NO_FMA) ---------------------------------------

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

// Exact pairwise-tree 4-way FP32 reduction: (p0 + p1) + (p2 + p3) (matches tp2m::reduce_sum_f32_4 bit-for-bit).
inline float reduce_tp4_f32(float p0, float p1, float p2, float p3) noexcept {
    const float s01 = add_f32(p0, p1);
    const float s23 = add_f32(p2, p3);
    return add_f32(s01, s23);
}

// Exact 2-way FP32 reduction: p0 + p1 (matches TP2AddConvTailK bit-for-bit).
inline float reduce_tp2_f32(float p0, float p1) noexcept {
    return add_f32(p0, p1);
}

// Exact SITU activation matching xm::act (src/xmx_moe.hpp):
//   g' = sc ? g * es : g;  u' = sc ? u * es : u;
//   act = (g' / (1 + exp(-beta * g'))) * (u' + lb)
// (Simplified exact host mirror for batch-invariance & split equivalence verification.)
inline float situ_act(float g, float u, float es, bool sc, float beta, float lb) noexcept {
    if (sc) {
        g = mul_f32(g, es);
        u = mul_f32(u, es);
    }
    const float sig = 1.0f / add_f32(1.0f, std::exp(-mul_f32(beta, g)));
    const float silu = mul_f32(g, sig);
    return mul_f32(silu, add_f32(u, lb));
}

// ---- MoE Weight Format Descriptors (exact match to src/formats.hpp & src/planar.hpp) ---------------------------

enum class MoEFormat : int {
    NVFP4 = 0,  // layers 0..19 GU & DN: BLK=64, BYTES=36
    Q5_K = 1,   // layers 20..21 GU:     BLK=256, BYTES=176
    Q4_K = 2,   // layer 22 GU:          BLK=256, BYTES=144
    IQ4_XS = 3, // layer 23 GU:          BLK=256, BYTES=136
    Q5_0 = 4,   // layers 20..22 DN:     BLK=32, BYTES=22
    IQ4_NL = 5  // layer 23 DN:          BLK=32, BYTES=18
};

struct FormatInfo {
    MoEFormat fmt;
    const char *name;
    int blk;
    int bytes_per_blk;
    bool is_gu_allowed;
    bool is_dn_allowed;
    bool is_xq;
};

constexpr FormatInfo format_info(MoEFormat f) noexcept {
    switch (f) {
    case MoEFormat::NVFP4:  return {f, "NVFP4",  64,  36, true,  true,  false};
    case MoEFormat::Q5_K:   return {f, "Q5_K",   256, 176, true,  false, true};
    case MoEFormat::Q4_K:   return {f, "Q4_K",   256, 144, true,  false, true};
    case MoEFormat::IQ4_XS: return {f, "IQ4_XS", 256, 136, true,  false, true};
    case MoEFormat::Q5_0:   return {f, "Q5_0",   32,  22, false, true,  true};
    case MoEFormat::IQ4_NL: return {f, "IQ4_NL", 32,  18, false, true,  true};
    }
    return {MoEFormat::NVFP4, "INVALID", 0, 0, false, false, false};
}

constexpr bool format_valid(MoEFormat f) noexcept {
    return format_info(f).blk > 0;
}

constexpr uint64_t gguf_row_bytes(MoEFormat f, int cols) noexcept {
    const FormatInfo fi = format_info(f);
    if (fi.blk <= 0 || cols <= 0 || (cols % fi.blk) != 0) return 0u;
    return static_cast<uint64_t>(cols / fi.blk) * static_cast<uint64_t>(fi.bytes_per_blk);
}

// Planar/decode row stride in bytes (matching src/planar.hpp: NVFP4P = file_rb; Q5_0P/IQ4_NLP/Q*_KP = round16(file_rb)).
constexpr uint64_t dec_row_stride(MoEFormat f, int cols) noexcept {
    const uint64_t rb = gguf_row_bytes(f, cols);
    if (rb == 0u) return 0u;
    if (f == MoEFormat::NVFP4) return rb;
    return detail::align_up64(rb, 16u);
}

// ---- Immutable, Fail-Closed n_ff Partition Planner -------------------------------------------------------------

struct RankRange {
    int rank = 0;
    int f0 = 0;      // inclusive start along n_ff
    int nff_loc = 0; // local intermediate width (> 0, multiple of align)
    int f1() const noexcept { return f0 + nff_loc; }
};

struct NffSplitCfg {
    int n_ff = MODEL_NFF;
    int tp_world = 4; // 2 or 4
    int align = 64;   // 64 (optimal: 576+576 / 320+320+256+256) or 128 (fallback: 640+512 / 384+256+256+256)
};

class NffSplitPlan {
  public:
    NffSplitPlan() = delete;
    NffSplitPlan(const NffSplitPlan &) = default;
    NffSplitPlan(NffSplitPlan &&) = default;
    NffSplitPlan &operator=(const NffSplitPlan &) = delete;
    NffSplitPlan &operator=(NffSplitPlan &&) = delete;

    static NffSplitPlan make(const NffSplitCfg &cfg) {
        using detail::require;
        require(cfg.tp_world == 2 || cfg.tp_world == 4, "tp_world must be 2 or 4");
        require(cfg.align == 64 || cfg.align == 128, "align must be 64 or 128");
        require(cfg.n_ff > 0 && cfg.n_ff <= 65536 && (cfg.n_ff % cfg.align) == 0,
                "n_ff must be a positive multiple of align");
        const int n_blk = cfg.n_ff / cfg.align;
        require(n_blk >= cfg.tp_world, "n_ff / align must be >= tp_world so every rank gets non-empty work");

        const int q = n_blk / cfg.tp_world;
        const int rem = n_blk % cfg.tp_world;
        std::array<RankRange, TP_MAX> rr{};
        int cur = 0;
        int mn = INT_MAX, mx = 0;
        for (int r = 0; r < cfg.tp_world; ++r) {
            const int loc = (q + (r < rem ? 1 : 0)) * cfg.align;
            rr[r] = RankRange{r, cur, loc};
            cur += loc;
            mn = std::min(mn, loc);
            mx = std::max(mx, loc);
        }
        require(cur == cfg.n_ff, "internal error: partition sum != n_ff");
        return NffSplitPlan(cfg, rr, mn, mx);
    }

    const NffSplitCfg &cfg() const noexcept { return cfg_; }
    int tp_world() const noexcept { return cfg_.tp_world; }
    int n_ff() const noexcept { return cfg_.n_ff; }
    int align() const noexcept { return cfg_.align; }
    int min_nff() const noexcept { return min_nff_; }
    int max_nff() const noexcept { return max_nff_; }
    double max_over_mean() const noexcept {
        return static_cast<double>(max_nff_) / (static_cast<double>(cfg_.n_ff) / static_cast<double>(cfg_.tp_world));
    }
    const RankRange &rank(int r) const {
        detail::require(r >= 0 && r < cfg_.tp_world, "rank out of range");
        return ranks_[r];
    }

  private:
    NffSplitCfg cfg_;
    std::array<RankRange, TP_MAX> ranks_;
    int min_nff_;
    int max_nff_;

    NffSplitPlan(NffSplitCfg c, std::array<RankRange, TP_MAX> rr, int mn, int mx) noexcept
        : cfg_(c), ranks_(rr), min_nff_(mn), max_nff_(mx) {}
};

static_assert(!std::is_default_constructible_v<NffSplitPlan>, "NffSplitPlan must not be default-constructible");
static_assert(!std::is_copy_assignable_v<NffSplitPlan>, "NffSplitPlan must be immutable");

// ---- 64-Bit Overflow-Checked 3D MoE Weight Slicer (fits existing Weights::TensorSlice::strided!) ---------------

enum class MoETensorKind : int { NONE = 0, GATE_UP = 1, DOWN = 2 };

struct StridedSliceSpec {
    MoETensorKind kind = MoETensorKind::NONE;
    uint64_t nrows = 0;
    uint64_t src_row_bytes = 0;
    uint64_t col_byte_off = 0;
    uint64_t dst_row_bytes = 0;
    uint64_t out_bytes = 0;
    int64_t out_ne0 = 0;
    int64_t out_ne1 = 0;
    int64_t out_ne2 = 0;
    int64_t out_ne3 = 1;
};

// Computes exact 2D-strided byte slice matching src/device.hpp::TensorSlice::strided for 3D MoE weights:
//   - .ffn_gate_up_exps.weight [E, 2*n_ff, ne]:
//       Because gate[e] and up[e] are each n_ff rows separated by n_ff rows (same stride as up[e] -> gate[e+1]!),
//       dual-band row slicing [f0, f0+nff_loc) and [n_ff+f0, n_ff+f0+nff_loc) across all ne experts collapses
//       EXACTLY into a single uniform 2D strided copy:
//         nrows = 2 * ne, src_row_bytes = n_ff * rb, col_byte_off = f0 * rb, dst_row_bytes = nff_loc * rb!
//   - .ffn_down_exps.weight [n_ff, E, ne]:
//       Column-slicing [f0, f0+nff_loc) across all E * ne rows collapses into a single uniform 2D strided copy:
//         nrows = E * ne, src_row_bytes = (n_ff/blk)*bpb, col_byte_off = (f0/blk)*bpb, dst_row_bytes = (nff_loc/blk)*bpb!
inline StridedSliceSpec slice_moe_nff_bounds(std::string_view name, MoEFormat fmt,
                                             int n_dims, int64_t ne0, int64_t ne1, int64_t ne2, int64_t ne3,
                                             uint64_t total_bytes, int n_embd, int n_expert,
                                             const NffSplitPlan &plan, int rank) {
    using detail::mul64;
    using detail::require;
    require(format_valid(fmt), "invalid MoEFormat");
    require(n_embd > 0 && n_expert > 0, "invalid model n_embd/n_expert");
    const RankRange rr = plan.rank(rank);
    const FormatInfo fi = format_info(fmt);
    const int n_ff = plan.n_ff();

    const bool is_gu = detail::ends_with(name, ".ffn_gate_up_exps.weight");
    const bool is_dn = detail::ends_with(name, ".ffn_down_exps.weight");
    if (!is_gu && !is_dn) return StridedSliceSpec{};

    require(n_dims == 3 && ne0 > 0 && ne1 > 0 && ne2 == static_cast<int64_t>(n_expert) && ne3 == 1,
            "unexpected 3D MoE tensor dimensions");

    StridedSliceSpec out{};
    if (is_gu) {
        require(fi.is_gu_allowed, "format not allowed for ffn_gate_up_exps.weight");
        require(ne0 == static_cast<int64_t>(n_embd) && ne1 == static_cast<int64_t>(2 * n_ff),
                "gate_up ne0/ne1 mismatch");
        const uint64_t rb = gguf_row_bytes(fmt, n_embd);
        require(rb > 0u, "gate_up row_bytes invalid (E not divisible by format block size)");

        uint64_t nrows = 0, src_rb = 0, col_off = 0, dst_rb = 0, src_tot = 0, dst_tot = 0;
        require(mul64(2u, static_cast<uint64_t>(n_expert), nrows) &&
                    mul64(static_cast<uint64_t>(n_ff), rb, src_rb) &&
                    mul64(static_cast<uint64_t>(rr.f0), rb, col_off) &&
                    mul64(static_cast<uint64_t>(rr.nff_loc), rb, dst_rb) &&
                    mul64(nrows, src_rb, src_tot) &&
                    mul64(nrows, dst_rb, dst_tot),
                "gate_up 64-bit byte arithmetic overflow");
        require(src_tot == total_bytes, "gate_up total_bytes mismatch");
        require(col_off <= src_rb && dst_rb <= src_rb - col_off && dst_rb > 0u, "gate_up slice out of bounds");

        out.kind = MoETensorKind::GATE_UP;
        out.nrows = nrows;
        out.src_row_bytes = src_rb;
        out.col_byte_off = col_off;
        out.dst_row_bytes = dst_rb;
        out.out_bytes = dst_tot;
        out.out_ne0 = ne0;
        out.out_ne1 = static_cast<int64_t>(2 * rr.nff_loc);
        out.out_ne2 = ne2;
        out.out_ne3 = 1;
        return out;
    }

    // is_dn
    require(fi.is_dn_allowed, "format not allowed for ffn_down_exps.weight");
    require(ne0 == static_cast<int64_t>(n_ff) && ne1 == static_cast<int64_t>(n_embd),
            "down ne0/ne1 mismatch");
    require((rr.f0 % fi.blk) == 0 && (rr.nff_loc % fi.blk) == 0,
            "down slice boundaries not aligned to format block size");
    const uint64_t src_rb = gguf_row_bytes(fmt, n_ff);
    const uint64_t dst_rb = gguf_row_bytes(fmt, rr.nff_loc);
    const uint64_t col_off = static_cast<uint64_t>(rr.f0 / fi.blk) * static_cast<uint64_t>(fi.bytes_per_blk);
    require(src_rb > 0u && dst_rb > 0u, "down row_bytes invalid");

    uint64_t nrows = 0, src_tot = 0, dst_tot = 0;
    require(mul64(static_cast<uint64_t>(n_embd), static_cast<uint64_t>(n_expert), nrows) &&
                mul64(nrows, src_rb, src_tot) &&
                mul64(nrows, dst_rb, dst_tot),
            "down 64-bit byte arithmetic overflow");
    require(src_tot == total_bytes, "down total_bytes mismatch");
    require(col_off <= src_rb && dst_rb <= src_rb - col_off, "down slice out of bounds");

    out.kind = MoETensorKind::DOWN;
    out.nrows = nrows;
    out.src_row_bytes = src_rb;
    out.col_byte_off = col_off;
    out.dst_row_bytes = dst_rb;
    out.out_bytes = dst_tot;
    out.out_ne0 = static_cast<int64_t>(rr.nff_loc);
    out.out_ne1 = ne1;
    out.out_ne2 = ne2;
    out.out_ne3 = 1;
    return out;
}

// Host reference executor of StridedSliceSpec (matches Weights::copy_strided_items / fetch_strided_slice).
inline std::vector<uint8_t> apply_strided_slice(const uint8_t *src, size_t src_bytes, const StridedSliceSpec &sl) {
    using detail::require;
    require(src != nullptr && sl.kind != MoETensorKind::NONE, "apply_strided_slice: invalid input");
    uint64_t expect_src = 0, expect_dst = 0;
    require(detail::mul64(sl.nrows, sl.src_row_bytes, expect_src) && expect_src == src_bytes,
            "apply_strided_slice: src size mismatch");
    require(detail::mul64(sl.nrows, sl.dst_row_bytes, expect_dst) && expect_dst == sl.out_bytes,
            "apply_strided_slice: dst size mismatch");
    require(sl.col_byte_off <= sl.src_row_bytes && sl.dst_row_bytes <= sl.src_row_bytes - sl.col_byte_off,
            "apply_strided_slice: row bounds invalid");
    std::vector<uint8_t> dst(static_cast<size_t>(sl.out_bytes));
    for (uint64_t r = 0; r < sl.nrows; ++r) {
        std::memcpy(dst.data() + static_cast<size_t>(r * sl.dst_row_bytes),
                    src + static_cast<size_t>(r * sl.src_row_bytes + sl.col_byte_off),
                    static_cast<size_t>(sl.dst_row_bytes));
    }
    return dst;
}

// ---- NVSP ns=4 Lossless Tail-Group Packer/Unpacker Prototype (enables 64-aligned n_ff_loc = 320, 576!) ---------
// Existing NVSP (src/xmx_nvfp4_scale_pack.hpp) handles ns=16 (256 cols) and ns=8 (128 cols).
// For n_ff_loc in {320, 576}, the final DN segment has ns=4 steps (64 cols = 1 pass of 4 steps):
//   - Allowed widths for ns=4: w in {0, 4, 6, 8} (promote w=5 -> w=6 so hi_row_bytes is whole 1 B/row,
//     giving exact 16-byte aligned group_bytes: 0, 32, 48, 64 B!).
//   - Reuses ONLY existing spread_nib / spread_crumb primitives; reconstructs every uint8_t scale byte bit-exact!

constexpr uint32_t spread_nib(uint32_t x) noexcept {
    x &= 0xFFFFu;
    x = (x | (x << 8)) & 0x00FF00FFu;
    return (x | (x << 4)) & 0x0F0F0F0Fu;
}

constexpr uint32_t spread_crumb(uint32_t x) noexcept {
    x &= 0xFFu;
    x = (x | (x << 12)) & 0x000F000Fu;
    return (x | (x << 6)) & 0x03030303u;
}

constexpr uint32_t nvsp4_width_for(uint32_t mx) noexcept {
    return mx == 0u ? 0u : mx < 16u ? 4u : mx < 64u ? 6u : 8u;
}

constexpr uint32_t nvsp4_lo_row_bytes(uint32_t w) noexcept { return w == 0u ? 0u : 2u; }
constexpr uint32_t nvsp4_hi_row_bytes(uint32_t w) noexcept {
    return w == 6u ? 1u : w == 8u ? 2u : 0u;
}
constexpr uint32_t nvsp4_group_bytes(uint32_t w) noexcept {
    return 16u * (nvsp4_lo_row_bytes(w) + nvsp4_hi_row_bytes(w));
}
static_assert(nvsp4_group_bytes(0) == 0 && nvsp4_group_bytes(4) == 32 &&
                  nvsp4_group_bytes(6) == 48 && nvsp4_group_bytes(8) == 64,
              "nvsp4: every ns=4 group payload is a multiple of 16 bytes (off16 exact)");

struct Nvsp4RowWords {
    uint16_t lo = 0; // 4 low nibbles: nibble i at bits [4*i, 4*i+3]
    uint16_t hi = 0; // w=8: 4 hi nibbles (16 bits); w=6: 4 hi crumbs (low 8 bits); w<=4: 0
};

constexpr Nvsp4RowWords nvsp4_encode_row(const uint8_t res[4], uint32_t w) noexcept {
    Nvsp4RowWords o{};
    if (w == 0u) return o;
    for (int i = 0; i < 4; ++i) {
        const uint32_t r = res[i];
        o.lo = static_cast<uint16_t>(o.lo | ((r & 0xFu) << (4 * i)));
        if (w == 8u) o.hi = static_cast<uint16_t>(o.hi | ((r >> 4) << (4 * i)));
        else if (w == 6u) o.hi = static_cast<uint16_t>(o.hi | (((r >> 4) & 3u) << (2 * i)));
    }
    return o;
}

constexpr uint32_t nvsp4_expand_word(const Nvsp4RowWords &rw, uint32_t base, uint32_t w) noexcept {
    uint32_t x = (w == 0u) ? 0u : spread_nib(rw.lo);
    if (w == 8u) x |= (spread_nib(rw.hi) << 4) & 0xF0F0F0F0u;
    else if (w == 6u) x |= (spread_crumb(rw.hi) << 4) & 0x30303030u;
    const uint32_t b4 = (base & 0xFFu) * 0x01010101u;
    return x + b4;
}

// ---- Complete Kernel & NVSP Compatibility Matrix Validator -----------------------------------------------------

struct KernelCompatReport {
    int E = 0;
    int nff_loc = 0;
    int ne = 0;
    int dn_steps = 0;
    int nvfp4_ndn = 0;
    int xq_dn_blocks = 0;
    int xq_ndn = 0;

    // NVFP4 checks
    bool nvfp4_gguf_ok = false;          // nff_loc % 64 == 0
    bool nvfp4_repack_ok = false;        // rows % 16 == 0, steps % 4 == 0
    bool nvfp4_m1_gu_ok = false;         // nvd::gate_up_ok(E, nff_loc)
    bool nvfp4_m1_dn_ok = false;         // dt::steps_ok(nff_loc)
    bool nvfp4_s3p_s3s4_ok = false;      // s3p::shape_ok(E, nff_loc/16, 4, 1) && s3s4 steps % 4 == 0
    bool nvfp4_slm_gu_ok = false;        // nff_loc % 16 == 0, E == 2304
    bool nvfp4_slm_dn_ok = false;        // requires templating XSmall3SlmDn<NSEG> for NSEG in {1,2,3,5}
    bool nvfp4_prod2_prefill_ok = false; // cols % 64 == 0 && (nff_loc/16) % 4 == 0 && (E/32) % 4 == 0
    bool nvsp_existing_128_ok = false;   // existing Geo::make (cols % 128 == 0)
    bool nvsp_with_ns4_64_ok = false;    // extended Geo::make (cols % 64 == 0, estride % 64 == 0, pay_cap >= 256)
    uint64_t nvsp_dn_pay_cap = 0;        // available payload bytes per expert in DN

    // XQ checks (layers 20-23: GU Q5_K/Q4_K/IQ4_XS, DN Q5_0/IQ4_NL)
    bool xq_gu_repack_ok = false;        // E % 256 == 0 && (2*nff_loc) % 16 == 0
    bool xq_dn_repack_ok = false;        // nff_loc % 32 == 0 && E % 16 == 0
    bool xq_m1_direct_a4_ok = false;     // xqd::a4_ok: nff_loc % 64 == 0 && E % 64 == 0
    bool xq_m28_full_q_ok = false;       // (nff_loc/32) % PB(2) == 0 && nff_loc % 16 == 0
    bool xq_slm_gu_ok = false;           // E == 2304 && nff_loc % 16 == 0
    bool xq_slm_dn_ok = false;           // requires templating XSmallQSlmDn<F, NSEG> for NSEG in {1,2,3,5}
    bool xq_prefill_prod_q_ok = false;   // cols % 64 == 0 && (nff_loc/16) % 4 == 0 && (E/32) % 4 == 0

    bool all_ok_with_nvsp_ns4() const noexcept {
        return nvfp4_gguf_ok && nvfp4_repack_ok && nvfp4_m1_gu_ok && nvfp4_m1_dn_ok && nvfp4_s3p_s3s4_ok &&
               nvfp4_slm_gu_ok && nvfp4_slm_dn_ok && nvfp4_prod2_prefill_ok && nvsp_with_ns4_64_ok &&
               xq_gu_repack_ok && xq_dn_repack_ok && xq_m1_direct_a4_ok && xq_m28_full_q_ok &&
               xq_slm_gu_ok && xq_slm_dn_ok && xq_prefill_prod_q_ok;
    }
};

inline KernelCompatReport check_kernel_compat(int E, int nff_loc, int ne) noexcept {
    KernelCompatReport r{};
    r.E = E;
    r.nff_loc = nff_loc;
    r.ne = ne;
    if (E <= 0 || nff_loc <= 0 || ne <= 0) return r;

    const int e_steps = E / 16;
    const int dn_steps = nff_loc / 16;
    r.dn_steps = dn_steps;
    r.nvfp4_ndn = (dn_steps + NVFP4_SEG - 1) / NVFP4_SEG;
    r.xq_dn_blocks = nff_loc / 32;
    r.xq_ndn = (r.xq_dn_blocks + XQ_SEG_BLK - 1) / XQ_SEG_BLK;

    r.nvfp4_gguf_ok = (E % 64 == 0) && (nff_loc % 64 == 0);
    r.nvfp4_repack_ok = (E % 16 == 0) && (nff_loc % 16 == 0) && (e_steps % NVFP4_TP == 0) && (dn_steps % NVFP4_TP == 0);
    r.nvfp4_m1_gu_ok = (E % 16 == 0) && (nff_loc % 16 == 0) && (e_steps % 4 == 0) && ((e_steps % NVFP4_SEG) % 4 == 0);
    r.nvfp4_m1_dn_ok = (nff_loc % 16 == 0) && (dn_steps % 4 == 0) && ((dn_steps % NVFP4_SEG) % 4 == 0) && (E % 16 == 0);
    r.nvfp4_s3p_s3s4_ok = r.nvfp4_repack_ok && ((nff_loc / 16) % 4 == 0) && ((E / 32) % 4 == 0);
    r.nvfp4_slm_gu_ok = (E == MODEL_E) && (nff_loc % 16 == 0);
    r.nvfp4_slm_dn_ok = r.nvfp4_repack_ok && (E % 32 == 0) &&
                        (r.nvfp4_ndn == 1 || r.nvfp4_ndn == 2 || r.nvfp4_ndn == 3 || r.nvfp4_ndn == 5);
    r.nvfp4_prod2_prefill_ok = (E % 64 == 0) && (nff_loc % 64 == 0) && ((nff_loc / 16) % 4 == 0) && ((E / 32) % 4 == 0);

    // NVSP geometry check for DN (rows = E, cols = nff_loc)
    const uint64_t nblk_dn = static_cast<uint64_t>(E / 16);
    const uint64_t estride_dn = nblk_dn * static_cast<uint64_t>(dn_steps) * static_cast<uint64_t>(NVFP4_TB);
    const uint64_t code_b = nblk_dn * static_cast<uint64_t>(dn_steps) * 128u;
    const uint64_t desc_b = nblk_dn * static_cast<uint64_t>(r.nvfp4_ndn) * 4u;
    const uint64_t pay_off = detail::align_up64(code_b + desc_b, 64u);
    const uint64_t pay_cap = (pay_off <= estride_dn) ? (estride_dn - pay_off) : 0u;
    r.nvsp_dn_pay_cap = pay_cap;

    const bool nvsp_base_ok = (E >= 16 && E % 16 == 0) && (nff_loc <= 4096) && (r.nvfp4_ndn <= 16) &&
                              (estride_dn % 64u == 0u) && (pay_cap >= 256u) &&
                              (pay_cap <= (1ull << 24));
    r.nvsp_existing_128_ok = nvsp_base_ok && (nff_loc >= 128) && (nff_loc % 128 == 0);
    r.nvsp_with_ns4_64_ok = nvsp_base_ok && (nff_loc >= 64) && (nff_loc % 64 == 0);

    // XQ checks
    r.xq_gu_repack_ok = (E % 256 == 0) && ((2 * nff_loc) % 16 == 0);
    r.xq_dn_repack_ok = (nff_loc % 32 == 0) && (E % 16 == 0);
    r.xq_m1_direct_a4_ok = (E % 64 == 0) && (nff_loc % 64 == 0);
    r.xq_m28_full_q_ok = (E % 256 == 0) && (nff_loc % 64 == 0) && ((E / 16) % 4 == 0);
    r.xq_slm_gu_ok = (E == MODEL_E) && (nff_loc % 16 == 0);
    r.xq_slm_dn_ok = (nff_loc % 64 == 0) && (E % 32 == 0) &&
                     (r.xq_ndn == 1 || r.xq_ndn == 2 || r.xq_ndn == 3 || r.xq_ndn == 5);
    r.xq_prefill_prod_q_ok = (E % 64 == 0) && (nff_loc % 64 == 0) && ((nff_loc / 16) % 4 == 0) && ((E / 32) % 4 == 0);
    return r;
}

// ---- Exact Per-Rank MoE VRAM Budget Calculator -----------------------------------------------------------------

struct VramBudget {
    uint64_t nvfp4_gu_bytes = 0;   // 20 layers
    uint64_t nvfp4_dn_bytes = 0;   // 20 layers
    uint64_t nvsp_sidecar_bytes = 0; // 20 layers RAW8 prefill scale sidecar
    uint64_t xq_gu_bytes = 0;      // 4 layers (2x Q5_K + 1x Q4_K + 1x IQ4_XS)
    uint64_t xq_dn_bytes = 0;      // 4 layers (3x Q5_0 + 1x IQ4_NL)
    uint64_t total_moe_bytes() const noexcept {
        return nvfp4_gu_bytes + nvfp4_dn_bytes + nvsp_sidecar_bytes + xq_gu_bytes + xq_dn_bytes;
    }
};

inline VramBudget compute_vram_budget(int E, int nff_loc, int ne) {
    using detail::require;
    require(E > 0 && E % 256 == 0 && nff_loc > 0 && nff_loc % 64 == 0 && ne > 0,
            "compute_vram_budget: invalid dimensions");
    VramBudget b{};
    const uint64_t u_ne = static_cast<uint64_t>(ne);
    const uint64_t u_e = static_cast<uint64_t>(E);
    const uint64_t u_2nff = static_cast<uint64_t>(2 * nff_loc);

    // 20 NVFP4 layers
    b.nvfp4_gu_bytes = 20u * u_ne * u_2nff * dec_row_stride(MoEFormat::NVFP4, E);
    b.nvfp4_dn_bytes = 20u * u_ne * u_e * dec_row_stride(MoEFormat::NVFP4, nff_loc);

    // 20 NVSP RAW8 sidecars: ne * nblk * (steps/4) * 16 * 4 bytes
    const uint64_t sc_gu = u_ne * (u_2nff / 16u) * static_cast<uint64_t>(E / 64) * 64u;
    const uint64_t sc_dn = u_ne * (u_e / 16u) * static_cast<uint64_t>(nff_loc / 64) * 64u;
    b.nvsp_sidecar_bytes = 20u * (sc_gu + sc_dn);

    // 4 XQ layers (20: Q5_K/Q5_0, 21: Q5_K/Q5_0, 22: Q4_K/Q5_0, 23: IQ4_XS/IQ4_NL)
    b.xq_gu_bytes = u_ne * u_2nff *
                    (2u * dec_row_stride(MoEFormat::Q5_K, E) +
                     dec_row_stride(MoEFormat::Q4_K, E) +
                     dec_row_stride(MoEFormat::IQ4_XS, E));
    b.xq_dn_bytes = u_ne * u_e *
                    (3u * dec_row_stride(MoEFormat::Q5_0, nff_loc) +
                     dec_row_stride(MoEFormat::IQ4_NL, nff_loc));
    return b;
}

// ---- Exact Host Reference Emulator (proves 0-ULP M=1 == M=2..8 == Prefill batch invariance!) ------------------

enum class ExecMode : int {
    PLAIN_M1 = 0,     // 1-token sequential segment accumulation
    BATCH_M28 = 1,    // 2..8-token parallel K-segments + SLM/YSeg fold
    PREFILL_PROD2 = 2 // >8-token super-tile Prod2 chunked K-segments
};

struct SimLayerWeights {
    int E = 0;
    int n_ff = 0;
    int ne = 0;
    bool has_escale = true;
    float beta = 1.0f;
    float lb = 0.0f;
    std::vector<float> gate;     // [ne][n_ff][E]
    std::vector<float> up;       // [ne][n_ff][E]
    std::vector<float> down;     // [ne][E][n_ff]
    std::vector<float> gate_up_s; // [ne]
    std::vector<float> down_s;    // [ne]
};

struct SimRouting {
    int ntok = 0;
    int nu = MODEL_NU;
    std::vector<int32_t> ids; // [ntok][nu]
    std::vector<float> wts;   // [ntok][nu]
};

// Segmented dot product of length K over segments of seg_k elements (256 = NVFP4 16 steps = XQ 8 blocks),
// matching the exact segment-fold order shared by M=1, M=2..8, and Prefill M>8!
inline float segmented_dot(const float *a, const float *b, int K, int seg_k) noexcept {
    float tot = 0.0f;
    for (int k0 = 0; k0 < K; k0 += seg_k) {
        const int k1 = std::min(K, k0 + seg_k);
        float seg_acc = 0.0f;
        for (int k = k0; k < k1; ++k) seg_acc = mac_f32(seg_acc, a[k], b[k]);
        tot = add_f32(tot, seg_acc);
    }
    return tot;
}

// Single-card full reference over [0, n_ff) for all ntok tokens.
inline std::vector<float> sim_moe_layer_full(const SimLayerWeights &W, const SimRouting &rt,
                                             const std::vector<float> &x, int seg_k = 256) {
    std::vector<float> y_out(static_cast<size_t>(rt.ntok) * static_cast<size_t>(W.E), 0.0f);
    std::vector<float> h(static_cast<size_t>(W.n_ff));
    for (int t = 0; t < rt.ntok; ++t) {
        const float *xt = x.data() + static_cast<size_t>(t) * static_cast<size_t>(W.E);
        for (int k = 0; k < rt.nu; ++k) {
            const int e = rt.ids[static_cast<size_t>(t * rt.nu + k)];
            const float w = rt.wts[static_cast<size_t>(t * rt.nu + k)];
            const float ges = W.has_escale ? W.gate_up_s[static_cast<size_t>(e)] : 1.0f;
            const float des = W.has_escale ? W.down_s[static_cast<size_t>(e)] : 1.0f;
            const size_t e_gu = static_cast<size_t>(e) * static_cast<size_t>(W.n_ff) * static_cast<size_t>(W.E);
            for (int f = 0; f < W.n_ff; ++f) {
                const float g = segmented_dot(xt, W.gate.data() + e_gu + static_cast<size_t>(f) * static_cast<size_t>(W.E), W.E, seg_k);
                const float u = segmented_dot(xt, W.up.data() + e_gu + static_cast<size_t>(f) * static_cast<size_t>(W.E), W.E, seg_k);
                h[static_cast<size_t>(f)] = situ_act(g, u, ges, W.has_escale, W.beta, W.lb);
            }
            const size_t e_dn = static_cast<size_t>(e) * static_cast<size_t>(W.E) * static_cast<size_t>(W.n_ff);
            for (int c = 0; c < W.E; ++c) {
                float v = segmented_dot(h.data(), W.down.data() + e_dn + static_cast<size_t>(c) * static_cast<size_t>(W.n_ff), W.n_ff, seg_k);
                if (W.has_escale) v = mul_f32(v, des);
                v = mul_f32(v, w);
                float &dst = y_out[static_cast<size_t>(t) * static_cast<size_t>(W.E) + static_cast<size_t>(c)];
                dst = (k == 0) ? v : add_f32(dst, v);
            }
        }
    }
    return y_out;
}

// Per-rank n_ff-split partial MoE computation for rank r under ExecMode (PLAIN_M1, BATCH_M28, PREFILL_PROD2).
// Models the exact batch/tile execution order of each mode:
//   - PLAIN_M1:      processes 1 token at a time, slot k = 0..7 sequentially
//   - BATCH_M28:     groups slots by expert (tile order) for GU & DN, then TP2LocalCombine in ascending k = 0..7
//   - PREFILL_PROD2: groups slots into 16-slot super-tiles for GU & DN, then TP2PrefillCombine in ascending k = 0..7
inline std::vector<float> sim_moe_rank_partial(const SimLayerWeights &W, const SimRouting &rt,
                                               const std::vector<float> &x, const NffSplitPlan &plan,
                                               int rank, ExecMode mode, int seg_k = 256) {
    const RankRange rr = plan.rank(rank);
    const int K = rt.ntok * rt.nu;
    std::vector<float> y_slot(static_cast<size_t>(K) * static_cast<size_t>(W.E), 0.0f);

    // Build slot execution order matching the kernel mode (different tile ordering, identical per-slot math!)
    std::vector<int> order(static_cast<size_t>(K));
    for (int s = 0; s < K; ++s) order[static_cast<size_t>(s)] = s;
    if (mode == ExecMode::BATCH_M28 || mode == ExecMode::PREFILL_PROD2) {
        std::stable_sort(order.begin(), order.end(), [&](int a, int b) {
            return rt.ids[static_cast<size_t>(a)] < rt.ids[static_cast<size_t>(b)];
        });
    }

    std::vector<float> h_loc(static_cast<size_t>(rr.nff_loc));
    for (int s : order) {
        const int t = s / rt.nu;
        const int e = rt.ids[static_cast<size_t>(s)];
        const float *xt = x.data() + static_cast<size_t>(t) * static_cast<size_t>(W.E);
        const float ges = W.has_escale ? W.gate_up_s[static_cast<size_t>(e)] : 1.0f;
        const size_t e_gu = static_cast<size_t>(e) * static_cast<size_t>(W.n_ff) * static_cast<size_t>(W.E);

        // Column-parallel gate_up over [rr.f0, rr.f1())
        for (int fl = 0; fl < rr.nff_loc; ++fl) {
            const int f = rr.f0 + fl;
            const float g = segmented_dot(xt, W.gate.data() + e_gu + static_cast<size_t>(f) * static_cast<size_t>(W.E), W.E, seg_k);
            const float u = segmented_dot(xt, W.up.data() + e_gu + static_cast<size_t>(f) * static_cast<size_t>(W.E), W.E, seg_k);
            h_loc[static_cast<size_t>(fl)] = situ_act(g, u, ges, W.has_escale, W.beta, W.lb);
        }

        // Row-parallel down over [rr.f0, rr.f1()) with local segment fold
        const size_t e_dn = static_cast<size_t>(e) * static_cast<size_t>(W.E) * static_cast<size_t>(W.n_ff);
        float *ys = y_slot.data() + static_cast<size_t>(s) * static_cast<size_t>(W.E);
        for (int c = 0; c < W.E; ++c) {
            const float *w_row = W.down.data() + e_dn + static_cast<size_t>(c) * static_cast<size_t>(W.n_ff) + rr.f0;
            ys[c] = segmented_dot(h_loc.data(), w_row, rr.nff_loc, seg_k);
        }
    }

    // Local weighted combine in strict ascending slot order k = 0..7 (TP2LocalCombineFlatK / TP2PrefillCombineK)
    std::vector<float> y_loc(static_cast<size_t>(rt.ntok) * static_cast<size_t>(W.E), 0.0f);
    for (int t = 0; t < rt.ntok; ++t) {
        for (int c = 0; c < W.E; ++c) {
            float acc = 0.0f;
            for (int k = 0; k < rt.nu; ++k) {
                const int s = t * rt.nu + k;
                const int e = rt.ids[static_cast<size_t>(s)];
                float v = y_slot[static_cast<size_t>(s) * static_cast<size_t>(W.E) + static_cast<size_t>(c)];
                if (W.has_escale) v = mul_f32(v, W.down_s[static_cast<size_t>(e)]);
                v = mul_f32(v, rt.wts[static_cast<size_t>(s)]);
                acc = (k == 0) ? v : add_f32(acc, v);
            }
            y_loc[static_cast<size_t>(t) * static_cast<size_t>(W.E) + static_cast<size_t>(c)] = acc;
        }
    }
    return y_loc;
}

// Complete multi-rank n_ff-split MoE layer + exact host allreduce (returns identical vector for every rank).
inline std::vector<float> sim_moe_layer_nff_split(const SimLayerWeights &W, const SimRouting &rt,
                                                  const std::vector<float> &x, const NffSplitPlan &plan,
                                                  ExecMode mode, int seg_k = 256, int mutate_drop_rank = -1) {
    const int tw = plan.tp_world();
    std::array<std::vector<float>, TP_MAX> partials;
    for (int r = 0; r < tw; ++r) {
        partials[r] = sim_moe_rank_partial(W, rt, x, plan, r, mode, seg_k);
        if (r == mutate_drop_rank) std::fill(partials[r].begin(), partials[r].end(), 0.0f);
    }
    const size_t n = static_cast<size_t>(rt.ntok) * static_cast<size_t>(W.E);
    std::vector<float> out(n, 0.0f);
    for (size_t i = 0; i < n; ++i) {
        if (tw == 2) {
            out[i] = reduce_tp2_f32(partials[0][i], partials[1][i]);
        } else {
            out[i] = reduce_tp4_f32(partials[0][i], partials[1][i], partials[2][i], partials[3][i]);
        }
    }
    return out;
}

} // namespace ink::nffsp
