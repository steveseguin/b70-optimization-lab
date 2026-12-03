#pragma once
// Host-testable planning for final-application live rows, DSpark pipeline carries, attention-prep layouts and dump
// suppression, control-tile reuse, the relative-bias distances a step reads and the ESIMD kernels' PE parts layout.
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace ink {

// live_q0's geometry: the last seven rows cover both four-tap convolutions; round down to attention's eight-row tile.
inline int live_tail_q0(int ntok) {
    constexpr int NEED = 2 * (4 - 1) + 1, MT = 8;
    return ntok < NEED + MT ? 0 : (ntok - NEED) / MT * MT;
}

// Full guard set for application 47 (physical layer 23). Q and R have no convolution or saved state: attn_prep only
// clips/scales Q and clips/scales R into Rc / its bias table. The suffix is legal only when the incumbent fused flash
// path is also restricted to this same suffix. Split and the query-projection knob are applied by app47_qprune_plan:
// attention's already-proven split behavior is independent of the new upstream optimization.
struct App47LiveSpec {
    int ntok = 0, app = -1, n_app = 0, physical = -1;
    bool att_live = true, no_prune = false, flash_tile = false, loop_message = false, swa = false;
    bool all_logits = false, drafter_features = false, drafter_hook = false, observer = false, keep_states = false;
    bool multi_sequence = false, route_stats = false, dump = false;
};
inline int app47_live_q0(const App47LiveSpec &s) {
    if (s.ntok < 1 || s.n_app != 48 || s.app != 47 || s.physical != 23 || !s.att_live || s.no_prune || !s.flash_tile ||
        s.loop_message || s.swa || s.all_logits || s.drafter_features || s.drafter_hook || s.observer || s.keep_states ||
        s.multi_sequence || s.route_stats || s.dump)
        return 0;
    return live_tail_q0(s.ntok);
}
struct App47QPrunePlan {
    int q0 = 0, rows = 0, dispatch_n = 0; // rows to compute now; dispatch_n remains the unpruned step's row count
    bool pruned() const { return q0 > 0; }
};
inline App47QPrunePlan app47_qprune_plan_from_lq0(int ntok, int lq0, bool enabled, bool split) {
    App47QPrunePlan p{};
    if (ntok < 1) return p;
    p.rows = p.dispatch_n = ntok;
    if (!enabled || split || lq0 <= 0 || lq0 >= ntok) return p;
    p.q0 = lq0;
    p.rows = ntok - lq0;
    return p;
}
inline App47QPrunePlan app47_qprune_plan(const App47LiveSpec &s, bool enabled, bool split) {
    const int lq0 = (s.ntok >= 1 && enabled && !split) ? app47_live_q0(s) : 0;
    return app47_qprune_plan_from_lq0(s.ntok, lq0, enabled, split);
}
// Byte displacement of row q0 in a float row-major buffer. Invalid geometry and every overflow fail closed.
inline bool app47_qprune_byte_offset(std::int64_t q0, std::int64_t row_stride, std::size_t &bytes) {
    bytes = 0;
    if (q0 < 0 || row_stride <= 0) return false;
    const std::size_t r = (std::size_t)q0, stride = (std::size_t)row_stride;
    if (r > SIZE_MAX / stride) return false;
    const std::size_t elems = r * stride;
    if (elems > SIZE_MAX / sizeof(float)) return false;
    bytes = elems * sizeof(float);
    return true;
}

// App 47's proven block-split path is restricted to the ordinary fused-tile case and a live suffix of at most eight
// rows. lq0 is the engine's app47_live_q0(live_spec), the same suffix upstream pruning and attn_flash_tile use; tile is
// the engine's fl_tile (including flash_min); pvb is fz::PVB. Zero means use attn_flash_tile. Keeping split, multi-row,
// sharded and PE-output cases closed preserves their incumbent dispatch and output handling. The kernels form
// pos0 + lq0, pos0 + ntok and (decode kernel) g0 + 16 - 1 in int: the exclusive end must stay <= INT_MAX - 15.
struct App47FlashDecArgs {
    bool enabled = true, tile = false, split = false, mrows = false;
    int shard_S = 0, pos0 = 0, ntok = 0, lq0 = 0;
    std::uint64_t dec_cap = 0;
    bool have_parts = false, pe_active = false;
    int min_nblk = 16, pvb = 128;
};
constexpr int APP47_FLASH_END_MARGIN = 15;
inline int app47_flash_dec_blocks(const App47FlashDecArgs &a) {
    if (a.pos0 < 0 || a.ntok < 1 || a.lq0 < 1 || a.lq0 >= a.ntok || a.min_nblk < 0 || a.pvb < 1) return 0;
    const std::uint64_t end = (std::uint64_t)a.pos0 + (std::uint64_t)a.ntok; // exclusive; never overflows (both < 2^31)
    if (end > (std::uint64_t)(std::numeric_limits<int>::max() - APP47_FLASH_END_MARGIN)) return 0;
    const std::uint64_t last = end - 1;
    const std::uint64_t nb = last / (std::uint64_t)a.pvb + 1, ln = (std::uint64_t)(a.ntok - a.lq0);
    if (!a.enabled || !a.tile || a.split || a.mrows || a.shard_S != 0 || !a.have_parts || a.pe_active || ln > 8 ||
        nb > (std::uint64_t)std::numeric_limits<int>::max() || nb < (std::uint64_t)a.min_nblk || ln * nb > a.dec_cap)
        return 0;
    return (int)nb;
}

// [p, p+n) is overwritten in every bounded drafter ring before this feed returns when at least ring tokens follow it.
inline bool dead_prompt_chunk(std::size_t N, std::size_t p, std::size_t n, int ring) {
    return ring > 0 && p <= N && n <= N - p && N - p - n >= (std::size_t)ring;
}

// The relative-bias distances a step reads (attn_prep INK_BIAS_LIVE): a row at position p adds table entry p - j for its
// keys j in [lo, p], lo >= 0, and only below ext, so every entry read is under min(ext, pmax + 1), pmax the furthest row
// position of the step (pmax < 0: all ext).
inline int bias_live_dist(int ext, int pmax) { return pmax < 0 || pmax >= ext ? ext : pmax + 1; }
// attn_prep's table segments of seg distances (ext a multiple of seg) that hold [0, live): at least one (the first one
// also writes the clipped R row); live <= 0 or >= ext: all ext / seg.
inline int bias_segs(int ext, int live, int seg) { return live <= 0 || live >= ext ? ext / seg : (live + seg - 1) / seg; }
// Kx / Vx have no inference consumer. Dump-enabled and INK_PREP_OPT=0 runs retain their original FP32 stores.
inline float *prep_kv_ptr(float *p, bool prep_opt, bool dump_on) { return prep_opt && !dump_on ? nullptr : p; }
inline void prep_kv_store(float *p, std::size_t i, float x) { if (p) p[i] = x; }

// A first normalized ctl_norm_tiles half is reusable only inside one three-module control loop. take() consumes the
// proof; control() arms it again only on its dense_t -> ctl_out_r64 path (neither writes Xd). Bitwise eps comparison
// also distinguishes signed zero and NaN payloads, although the engine currently passes the same 1e-6f constant.
struct CtlNormReuse {
    bool valid = false;
    const float *cur = nullptr, *xd = nullptr;
    int n = 0, E = 0;
    std::uint32_t eps = 0;
    static std::uint32_t bits(float f) { std::uint32_t u; std::memcpy(&u, &f, sizeof(u)); return u; }
    bool matches(const float *cur_, const float *xd_, int n_, int E_, float eps_) const {
        return valid && cur == cur_ && xd == xd_ && n == n_ && E == E_ && eps == bits(eps_);
    }
    bool take(const float *cur_, const float *xd_, int n_, int E_, float eps_) {
        const bool ok = matches(cur_, xd_, n_, E_, eps_);
        reset();
        return ok;
    }
    void arm(const float *cur_, const float *xd_, int n_, int E_, float eps_) {
        valid = true; cur = cur_; xd = xd_; n = n_; E = E_; eps = bits(eps_);
    }
    void reset() { *this = CtlNormReuse{}; }
};

// The ESIMD kernels' parts layout "PE" (xmx_esimd.hpp splite) for a step of n <= 8 rows: rows padded to pe_mp(n) =
// 1, 2, 4 or 8 (Engine::with_mp's choice), value (t, k) at pe_index(mp, t, k) in each part, the parts cols * mp apart.
// splite's ((((g * 8 + j) * 2 + s) * MP + t) * 16 + e with g = k / 256, j = k % 256 / 32, s = k % 32 / 16, e = k % 16:
// (g * 8 + j) * 2 + s = k / 16.
inline int pe_mp(int n) { return n <= 1 ? 1 : n == 2 ? 2 : n <= 4 ? 4 : 8; }
inline std::size_t pe_index(int mp, int t, int k) { return ((std::size_t)(k >> 4) * mp + t) * 16 + (k & 15); }
// PE parts written by the kernel that makes the values (bfsplit.hpp pe_store; engine INK_WO_MR_PE): a step of m rows
// (mp = pe_mp(m)), a launch's row t is the step's row t0 + t; rows m..mp-1 are written as zeros by the launch holding
// row 0. pe null: none. pe_shape_ok: the host's check of a launch of n rows of cols values each.
struct PeOut { std::uint16_t *pe = nullptr; int mp = 0, m = 0, t0 = 0, cols = 0; };
inline bool pe_shape_ok(const PeOut &o, int n, int cols) {
    return !o.pe || (o.m >= 1 && o.m <= 8 && o.mp == pe_mp(o.m) && n >= 1 && n <= o.m && o.t0 >= 0 && o.t0 <= o.m - n &&
                     o.cols == cols && cols >= 256 && cols % 256 == 0);
}

inline bool live_parse_flag(const char *name, const char *text, bool def) {
    if (!text) return def;
    if (std::strcmp(text, "0") == 0) return false;
    if (std::strcmp(text, "1") == 0) return true;
    throw std::runtime_error(std::string(name) + "='" + text + "': expected 0 or 1");
}
inline bool live_env_flag(const char *name, bool def) { return live_parse_flag(name, std::getenv(name), def); }
// Validate strict 0/1 R13/R14/R15/R16 engine switches before GGUF open, Device creation, or weight upload (single-card and split).
inline void validate_r13_env_flags() {
    (void)live_env_flag("INK_DOWN_TAIL", true);
    (void)live_env_flag("INK_PREP_DC", true);
    (void)live_env_flag("INK_APP47_QPRUNE", true);
    (void)live_env_flag("INK_NO_PRUNE", false);
    (void)live_env_flag("INK_APP47_FLASH_DEC", true);
    (void)live_env_flag("INK_NVFP4_PPAIR", true);
    (void)live_env_flag("INK_ATTN_SHORT", true);
    (void)live_env_flag("INK_S3P", true);
    (void)live_env_flag("INK_ROUTE_OPT", true);
    (void)live_env_flag("INK_XQ_DIRECT", true);
    (void)live_env_flag("INK_PROD2_PPAIR", true);
    (void)live_env_flag("INK_ROUTE_GRP_OPT", true);
    (void)live_env_flag("INK_MIX_LIVE", true);
    (void)live_env_flag("INK_CTL64_PACK", true);
    (void)live_env_flag("INK_CTL_DOWN_FUSED", true);
    (void)live_env_flag("INK_CTL_DOWN_M", true);
    (void)live_env_flag("INK_MOE_FOLD_OPT", true);
    (void)live_env_flag("INK_ATTN_IN_PE", true);
    (void)live_env_flag("INK_ROUTER_WIDE", true);
    (void)live_env_flag("INK_XQ_DOWN_TAIL", true);
    (void)live_env_flag("INK_Q6C", true);
    (void)live_env_flag("INK_S3P_SCALE4", true);
    (void)live_env_flag("INK_DSP_FFN_REG", true);
    (void)live_env_flag("INK_FFN_TAIL_PAR", true);
    (void)live_env_flag("INK_ATTN_WIN_NORM", true);
    (void)live_env_flag("INK_FXLS_SKIP_XMX", true);
    (void)live_env_flag("INK_LOOP_MIX_NOPRIV", true);
    (void)live_env_flag("INK_WIDE_SOFTCAP_ARGMAX", true);
#ifndef INK_WIDE_MULTI
    (void)live_env_flag("INK_NVSP", true);
    (void)live_env_flag("INK_NVFP4_PARTIAL_PACK", true);
    (void)live_env_flag("INK_NVFP4_SCRATCH_PACK", true);
    (void)live_env_flag("INK_TP_REDUCE_SIMD_LOW", true);
    (void)live_env_flag("INK_XSMALL3_SLM", true);
    (void)live_env_flag("INK_XSMALL_Q_SLM", true);
    (void)live_env_flag("INK_XWO_G2", true);
    (void)live_env_flag("INK_OUT_Q6", true);
    (void)live_env_flag("INK_ROUTER_KS5", true);
#endif
}
// Single-sequence windowed decode/DSpark short-row geometry (attn_win_fused_short<512, CS>): every row of the step
// has at most 512 keys (overflow-safe host proof matching attn_win_short.hpp's WG=512 contract).
inline bool attn_win_short_ok(bool enabled, int pos0, int ntok, int win) {
    if (!enabled || pos0 < 0 || ntok < 1 || ntok > 8 || win <= 0 || win > 1024) return false;
    const std::int64_t p = (std::int64_t)pos0 + (std::int64_t)(ntok - 1);
    const std::int64_t lo = std::max<std::int64_t>(0, p - (std::int64_t)win + 1);
    return (p - lo + 1) <= 512;
}
// INK_WO_TAIL (engine wo_tail): unset 2, else exactly "0", "1" or "2"
inline int wo_tail_parse(const char *text) {
    if (!text) return 2;
    for (int v = 0; v <= 2; ++v)
        if (text[0] == '0' + v && text[1] == '\0') return v;
    throw std::runtime_error(std::string("INK_WO_TAIL='") + text + "': expected 0, 1 or 2");
}

// required is carry_slots(a0): every target block/current/bank row. Drafter rows are added only for a live carry.
// A required row is never removed, including one numerically equal to a drafter feature row.
inline std::vector<int> pipeline_carry_rows(const std::vector<int> &required, const std::vector<int> &drafter_extra,
                                            const int *feat_vis, bool has_feat, bool with_drafter, int a0) {
    std::vector<int> v = required;
    auto add = [&](int x) { if (x >= 0 && x < a0) v.push_back(x); };
    if (with_drafter) {
        for (int x : drafter_extra) add(x);
        if (has_feat) for (int j = 0; j < 3; ++j) add(feat_vis[j]);
    }
    std::sort(v.begin(), v.end());
    v.erase(std::unique(v.begin(), v.end()), v.end());
    return v;
}

} // namespace ink
