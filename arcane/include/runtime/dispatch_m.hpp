#pragma once
// Wave-8B/8C verify-mode batch-invariance guard.
//
// A speculative verify pass runs M_ver = 1 + n_draft rows (M <= 8) through the
// target trunk. Its greedy output must be bit-identical to M_ver serial M=1
// decode steps, so every M-threshold that only *selects* a kernel family
// (XMX vs SIMD GEMV, fused vs unfused, row-chunk width) must pick what M=1
// would have picked. Kernels still launch with the real M rows.
//
//   b70::VerifyScope vs;                       // inside the verify section of one rank
//   const int Md = b70::dispatch_m(M);           // 1 while the scope is live, else M
//   chunk = b70::verify_chunk_cap(chunk, vmax);  // <= min(B70_VERIFY_CHUNK, vmax) rows
//
// The flag is thread-local on purpose: at TP>1 every rank runs on its own
// thread, drafting and DC-GDN replay must never see it, and ranks enter and
// leave their verify sections at different times. Capability limits (inline
// token arrays, SLM sizes) keep using the real M.
//
// verify_chunk_cap(chunk, vmax): launchers that split M rows into internal
// chunks use a chunk of at most min(B70_VERIFY_CHUNK, vmax) rows in verify
// mode. `vmax` is the widest chunk for which the kernel family the launcher
// runs for this shape is per-row identical to the family its M=1 path runs
// (same K-split, same per-row reduction order, same lane-to-K mapping, so the
// same bits). Launchers pass vmax = 1 for every family where that has not
// been shown from the kernel source; those chunks run the very M=1 template
// serial decode runs, exact by construction.
//
// Wave-8C: B70_VERIFY_CHUNK=1..8, default 8 (one weight pass for the whole
// DFlash-2 verify block wherever the launcher proves vmax >= M_ver). Setting
// B70_VERIFY_CHUNK=1 restores the Wave-8B one-row behaviour everywhere; it is
// the A/B control for `b70_engine --verify-census` (spec test V4).
//
// verify_wide_grf(): the M_CONST = 5..8 instantiations that only verify mode
// reaches carry up to 8 rows of accumulators/activations. Wave-9Y verified on
// bmg_g31 .ze_info that all 18 verify_wide_grf ESIMD kernels compile with 0 B
// spill/private/scratch at 128-GRF (default 128), eliminating Xe2 128<->256
// GRF repartition drains (+1.7% 1x / +2.3% 4x Qwen4 XeBit4 DF2, 0-ULP exact);
// pass -DB70_VERIFY_WIDE_GRF=256 to restore the wide register file if needed.

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>

#ifndef B70_VERIFY_WIDE_GRF
#define B70_VERIFY_WIDE_GRF 128
#endif
static_assert(B70_VERIFY_WIDE_GRF == 128 || B70_VERIFY_WIDE_GRF == 256,
              "B70_VERIFY_WIDE_GRF must be 128 or 256");

namespace b70 {
namespace detail {
inline bool& verify_mode_flag() noexcept {
    static thread_local bool flag = false;
    return flag;
}
inline bool& drafter_mode_flag() noexcept {
    static thread_local bool flag = false;
    return flag;
}
} // namespace detail

// Widest verify block (1 anchor + up to 7 DFlash-2 drafts).
inline constexpr int kVerifyChunkMax = 8;

inline bool verify_mode_on() noexcept { return detail::verify_mode_flag(); }

// True only inside a DrafterScope (DFlash-2 drafter forward). Gates the
// B70_DF2_ESIMD_M8 M=5..8 ESIMD GEMV path so target prefills / MTP never take it.
inline bool drafter_mode_on() noexcept { return detail::drafter_mode_flag(); }

// Row count used for kernel-family selection only.
inline int dispatch_m(int M) noexcept {
    return (detail::verify_mode_flag() && M > 1) ? 1 : M;
}

// Verify-mode row-chunk width: B70_VERIFY_CHUNK=1..8 (default 8). The
// launcher-specific `vmax` in verify_chunk_cap() further limits it.
inline std::atomic<int>& verify_chunk_width_storage() noexcept {
    static std::atomic<int> w{[] {
        const char* s = std::getenv("B70_VERIFY_CHUNK");
        const int v = (s && *s) ? std::atoi(s) : kVerifyChunkMax;
        return (v < 1) ? 1 : ((v > kVerifyChunkMax) ? kVerifyChunkMax : v);
    }()};
    return w;
}

inline int verify_chunk_width() noexcept {
    return verify_chunk_width_storage().load(std::memory_order_relaxed);
}

inline void set_verify_chunk_width(int v) noexcept {
    const int c = (v < 1) ? 1 : ((v > kVerifyChunkMax) ? kVerifyChunkMax : v);
    verify_chunk_width_storage().store(c, std::memory_order_relaxed);
}

// Internal row-chunk width cap for launchers that loop over row chunks.
// Outside verify mode `chunk` is returned unchanged.
inline int verify_chunk_cap(int chunk, int vmax) noexcept {
    if (!detail::verify_mode_flag()) return chunk;
    int w = verify_chunk_width();
    if (vmax < w) w = vmax;
    if (w < 1) w = 1;
    return (chunk > w) ? w : chunk;
}

// Legacy form: no launcher-specific limit beyond B70_VERIFY_CHUNK.
inline int verify_chunk_cap(int chunk) noexcept {
    return verify_chunk_cap(chunk, kVerifyChunkMax);
}

// GRF mode for an M_CONST instantiation: wide only above `narrow_max` rows.
constexpr int verify_wide_grf(int m_const, int narrow_max) noexcept {
    return (m_const > narrow_max) ? B70_VERIFY_WIDE_GRF : 128;
}

// RAII guard. Nests: the previous state is restored on destruction.
class VerifyScope {
public:
    explicit VerifyScope(bool enable = true) noexcept : prev_(detail::verify_mode_flag()) {
        detail::verify_mode_flag() = prev_ || enable;
    }
    ~VerifyScope() { detail::verify_mode_flag() = prev_; }
    VerifyScope(const VerifyScope&) = delete;
    VerifyScope& operator=(const VerifyScope&) = delete;
    VerifyScope(VerifyScope&&) = delete;
    VerifyScope& operator=(VerifyScope&&) = delete;

private:
    bool prev_;
};

// RAII guard for the DFlash-2 drafter forward only (same pattern as VerifyScope).
// Thread-local: target trunk / MTP work on this or other ranks never sees it.
class DrafterScope {
public:
    explicit DrafterScope(bool enable = true) noexcept : prev_(detail::drafter_mode_flag()) {
        detail::drafter_mode_flag() = prev_ || enable;
    }
    ~DrafterScope() { detail::drafter_mode_flag() = prev_; }
    DrafterScope(const DrafterScope&) = delete;
    DrafterScope& operator=(const DrafterScope&) = delete;
    DrafterScope(DrafterScope&&) = delete;
    DrafterScope& operator=(DrafterScope&&) = delete;

private:
    bool prev_;
};

// -----------------------------------------------------------------------------
// Wave-8E quality/speed mode (b70_engine --mode lossless|balanced|speed).
//
//   lossless (default): FP16 KV, every expert, exact greedy speculative acceptance. Output is the
//                       unchanged model's greedy output (MTP=0 == MTP == DFlash-2), bit for bit.
//   balanced          : Q8_0 KV (block-32) + ESIMD XMX hc_up prefill + 1-pass 16-bit ViT XMX GEMM
//                       (B70_VIT_FAST_FP16). Near-lossless, not bit-exact.
//   speed             : balanced + MoE expert pruning (top-k < expert_used_count) + relaxed
//                       speculative acceptance (accept a draft whose target logit is within
//                       `delta` nats of the target argmax). Lossy by design; never a default.
//
// The KV format is fixed when the cache is allocated; the other levers switch at runtime
// (`--serve` commands `O mode`, `O speed_topk`, `O speed_delta_milli`, `O esimd_hc_up`).
// -----------------------------------------------------------------------------
enum class QualityMode : int { Lossless = 0, Balanced = 1, Speed = 2 };

inline constexpr int   kSpeedTopKDefault  = 6;      // active MoE experts in speed mode
inline constexpr float kSpeedDeltaDefault = 1.50f;  // relaxed-acceptance logit margin (nats) in speed mode
inline constexpr int   kSpeedDeltaMilliMax = 3000;  // `O speed_delta_milli` upper bound (3.0 nats)

inline const char* quality_mode_name(QualityMode m) noexcept {
    switch (m) {
        case QualityMode::Balanced: return "balanced";
        case QualityMode::Speed:    return "speed";
        default:                    return "lossless";
    }
}

// Accepts "lossless|balanced|speed" or "0|1|2". Returns false (out untouched) otherwise.
inline bool parse_quality_mode(const char* s, QualityMode& out) noexcept {
    if (!s) return false;
    if (std::strcmp(s, "lossless") == 0 || std::strcmp(s, "0") == 0) { out = QualityMode::Lossless; return true; }
    if (std::strcmp(s, "balanced") == 0 || std::strcmp(s, "1") == 0) { out = QualityMode::Balanced; return true; }
    if (std::strcmp(s, "speed") == 0    || std::strcmp(s, "2") == 0) { out = QualityMode::Speed;    return true; }
    return false;
}

// Wave-8G TP decode allreduce wire (--decode-wire, B70_TP_DECODE_WIRE, `O decode_wire 0|1|2`).
//   f32 : FP32 partials (the exact, lossless wire).
//   bf16: BF16 partials, FP32 host sum, BF16 result (half the PCIe bytes; lossy, so never in lossless:
//         requesting it with lossless fails closed, and lossless is refused while it is requested).
//   auto: f32 in lossless, bf16 in balanced / speed (decode only: tp > 1, M <= 8, M * E >= 2048, M * E % 16 == 0).
enum class DecodeWire : int { F32 = 0, BF16 = 1, Auto = 2 };

inline const char* decode_wire_name(DecodeWire w) noexcept {
    switch (w) {
        case DecodeWire::F32:  return "f32";
        case DecodeWire::BF16: return "bf16";
        default:               return "auto";
    }
}

// Accepts "auto|f32|fp32|bf16" or "0|1|2" (the `O decode_wire` numbering). Returns false (out untouched) otherwise.
inline bool parse_decode_wire(const char* s, DecodeWire& out) noexcept {
    if (!s) return false;
    if (std::strcmp(s, "f32") == 0 || std::strcmp(s, "fp32") == 0 || std::strcmp(s, "0") == 0) { out = DecodeWire::F32;  return true; }
    if (std::strcmp(s, "bf16") == 0 || std::strcmp(s, "1") == 0)                              { out = DecodeWire::BF16; return true; }
    if (std::strcmp(s, "auto") == 0 || std::strcmp(s, "2") == 0)                              { out = DecodeWire::Auto; return true; }
    return false;
}

// The wire a request resolves to under a mode (before the per-collective shape checks).
inline constexpr bool decode_wire_is_bf16(DecodeWire req, QualityMode mode) noexcept {
    return mode != QualityMode::Lossless && (req == DecodeWire::BF16 || req == DecodeWire::Auto);
}

// Can `req` run under `mode`? Only an explicit bf16 request conflicts (with lossless).
inline constexpr bool decode_wire_allowed(DecodeWire req, QualityMode mode) noexcept {
    return !(req == DecodeWire::BF16 && mode == QualityMode::Lossless);
}

// B70_ESIMD_HC_UP: ESIMD XMX hc_up pre-mean prefill kernel (M >= 64, Q8_0_P). The env var sets the
// process default (off); balanced/speed switch it on at runtime. Lossless keeps the env default.
inline bool esimd_hc_up_env_default() noexcept {
    static const bool v = [] {
        const char* s = std::getenv("B70_ESIMD_HC_UP");
        return (s && *s) ? (std::atoi(s) != 0) : false;
    }();
    return v;
}

inline bool esimd_hc_up_env_explicit() noexcept {
    static const bool v = [] {
        const char* s = std::getenv("B70_ESIMD_HC_UP");
        return s && *s;
    }();
    return v;
}

namespace detail {
inline std::atomic<bool>& esimd_hc_up_storage() noexcept {
    static std::atomic<bool> v{esimd_hc_up_env_default()};
    return v;
}
} // namespace detail

inline bool esimd_hc_up_enabled() noexcept {
    return detail::esimd_hc_up_storage().load(std::memory_order_relaxed);
}

inline void set_esimd_hc_up_enabled(bool on) noexcept {
    detail::esimd_hc_up_storage().store(on, std::memory_order_relaxed);
}

// hc_up setting implied by a mode: lossless -> env default; balanced/speed -> on, unless the
// environment pins B70_ESIMD_HC_UP explicitly (an explicit env setting always wins).
inline bool esimd_hc_up_for_mode(QualityMode m) noexcept {
    if (m == QualityMode::Lossless || esimd_hc_up_env_explicit()) return esimd_hc_up_env_default();
    return true;
}

// Wave-16U B70_VIT_FAST_FP16: 1-pass BF16/FP16 ViT XMX GEMM (vit_xe2::Gemm<WT, true>) for 16-bit ViT
// weights. The exact path rounds each FP32 activation tile to hi + lo 16-bit halves and runs two DPAS per
// sub-tile; the fast path rounds once (RNE) and runs one, so it can change the picture rows (never lossless).
// apply_quality_mode switches it at runtime: lossless off, balanced / speed on (`O mode 0 -> 1 -> 0` follows).
// Environment override, parsed once (only the override is cached; auto always reads the live switch):
//   unset / "" / auto      -> the runtime switch (off until a mode turns it on)
//   1 / true / on / yes    -> always on        0 / false / off / no -> always off
//   anything else          -> always off (fails closed to the exact path)
inline constexpr int kVitFastFp16Auto = -1;

inline int vit_fast_fp16_env_override() noexcept {
    static const int v = [] {
        const char* s = std::getenv("B70_VIT_FAST_FP16");
        if (!s || !*s) return kVitFastFp16Auto;
        char low[8] = {};
        size_t i = 0;
        for (; s[i] && i + 1 < sizeof(low); ++i) {
            const char c = s[i];
            low[i] = (c >= 'A' && c <= 'Z') ? char(c - 'A' + 'a') : c;
        }
        if (s[i]) return 0;   // longer than any accepted spelling
        if (std::strcmp(low, "auto") == 0) return kVitFastFp16Auto;
        if (std::strcmp(low, "1") == 0 || std::strcmp(low, "true") == 0 || std::strcmp(low, "on") == 0 ||
            std::strcmp(low, "yes") == 0)
            return 1;
        return 0;
    }();
    return v;
}

namespace detail {
inline std::atomic<bool>& vit_fast_fp16_storage() noexcept {
    static std::atomic<bool> v{false};
    return v;
}
} // namespace detail

inline void set_vit_fast_fp16(bool on) noexcept {
    detail::vit_fast_fp16_storage().store(on, std::memory_order_relaxed);
}

inline bool vit_fast_fp16_enabled() noexcept {
    const int forced = vit_fast_fp16_env_override();
    if (forced != kVitFastFp16Auto) return forced != 0;
    return detail::vit_fast_fp16_storage().load(std::memory_order_relaxed);
}

// Picture-cache isolation: an encoder whose XMX GEMMs run 1-pass reports its projector identity XORed with
// this tag ("VIT_FP16"), so rows cached in one precision are never served to a turn in the other.
inline constexpr uint64_t kVitFastFp16IdentityTag = 0x5649545f46503136ull;

inline constexpr uint64_t vit_fast_fp16_identity(uint64_t base) noexcept {
    return base ^ kVitFastFp16IdentityTag;
}

// Byte-digest form (SHA-256 identities): the tag goes into the first eight bytes, little-endian.
template <size_t N>
inline std::array<uint8_t, N> vit_fast_fp16_identity(const std::array<uint8_t, N>& base) noexcept {
    static_assert(N >= 8, "identity digest shorter than the tag");
    std::array<uint8_t, N> out = base;
    for (size_t i = 0; i < 8; ++i) out[i] = uint8_t(out[i] ^ uint8_t(kVitFastFp16IdentityTag >> (8 * i)));
    return out;
}

// Speculative acceptance shared by MTP and DFlash-2 verify (identical inputs on every TP rank give
// an identical result on every rank).
//   ver_toks[0..nd]  : anchor + nd drafted tokens fed to the verify pass
//   pred[0..nd]      : exact target argmax of each verify row
//   best_vals/draft_vals (nullable): target logit of pred[j] / of ver_toks[j + 1] on row j
// Row j accepts the draft exactly (pred[j] == ver_toks[j + 1]) or, when delta > 0, relaxed
// (draft logit >= best logit - delta; never a stop token, never past a target stop token).
// emit[0..k-1] receives the k emitted tokens: the accepted drafts (whose KV / recurrent state the
// verify pass committed) followed by the exact target argmax of row k - 1 (bonus / correction).
// With delta == 0 (or null value arrays) this is the exact greedy rule: emit[j] == pred[j].
template <class StopFn>
inline int spec_accept(const int32_t* ver_toks, const int32_t* pred, int nd, int max_new,
                       float delta, const float* best_vals, const float* draft_vals,
                       StopFn&& is_stop, int32_t* emit, int* n_relaxed = nullptr) noexcept {
    const bool relax = (delta > 0.0f) && (best_vals != nullptr) && (draft_vals != nullptr);
    int k = 1;
    int relaxed = 0;
    for (int j = 0; j < nd; ++j) {
        if (is_stop(pred[j]) || k >= max_new) break;
        const int32_t d = ver_toks[j + 1];
        const bool exact_hit = (pred[j] == d);
        const bool relaxed_hit = !exact_hit && relax && !is_stop(d) &&
                                 (draft_vals[j] >= best_vals[j] - delta);
        if (!exact_hit && !relaxed_hit) break;
        emit[j] = exact_hit ? pred[j] : d;
        relaxed += relaxed_hit ? 1 : 0;
        ++k;
    }
    emit[k - 1] = pred[k - 1];
    if (n_relaxed) *n_relaxed = relaxed;
    return k;
}
} // namespace b70
