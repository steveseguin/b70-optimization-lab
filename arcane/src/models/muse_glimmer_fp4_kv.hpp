#pragma once
// Muse Glimmer 1.5, Wave 2AO: K/V of the global layers in four bits (E2M1), Balanced and Speed only, off by default.
//
//   B70_MUSE_GLOBAL_KV_FP4=1            with --kv q8_0 on one card: layers with a sliding window keep FP16 K/V, the global ones take FP4
//   B70_MUSE_GLOBAL_KV_FP4_FMT=f16|e8m0 one scale per 32 values: FP16 (18 bytes per 32 values, default) or E8M0 (17)
//
// This is a compressed K/V cache and changes the output. It is not a default and no headline.
//
// Layout, per layer and side (K or V), H K/V heads of 128 values:
//   codes   uint8  [row][head][group 0..3][16]   64 bytes per head and row. Byte b of group g: the low nibble is dimension 32 g + b, the
//                                                high one dimension 32 g + 16 + b. Not the usual order of neighbours in a byte.
//   scales  FP16 or uint8 (E8M0) [row][head][group 0..3]
// The byte order is the one the kernels want: the transposed load of K and the VNNI load of V each unpack into two whole DPAS operands,
// and a SIMD16 writer owns one byte per lane and group.
//
// A value is units * step. The code is E2M1: bit 3 the sign, bits 0..2 the magnitude, whose units are {0, 1, 2, 3, 4, 6, 8, 12}, twice
// E2M1's own values. They fit int8, so the attention multiplies them with s8 DPAS as it does Q8_0. The step is what is stored:
//   F16    the largest magnitude / 12, rounded to FP16 (nearest even, at most 65504)
//   E8M0   2^floor(log2(largest magnitude / 6)), code c: 2^(c - 128). The largest magnitude is then 6 .. 12 units
// The codes are those of xe2_dsv41_kv_fp4.hpp (e2m1_encode with a scale of two steps, e8m0_encode_floor): to the nearest, ties to the
// even code; NaN gives +0 and does not count for the scale; Inf saturates; -0 keeps code 8 and reads as 0. An E8M0 block with an Inf
// gets code 254. The attention takes codes 254 and 255, and FP16 scales of Inf or NaN, for NaN.
//
// The host part needs no SYCL (B70_SHARED_HOST_ONLY).
#include "muse_glimmer_multislot.hpp"

#include <algorithm>
#include <bit>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace b70::muse::fp4kv {

enum class Fp4ScaleFmt : uint8_t { F16, E8M0 };
enum class KvFmt : uint8_t { F16, Q8, Fp4 };
// The format of the scales of the global layers, or nothing when they are not FP4.
using GlobalFp4 = std::optional<Fp4ScaleFmt>;

inline constexpr int kGroup = 32;                               // values per scale
inline constexpr int kHeadDim = 128, kHeadCodeBytes = 64;       // of one K/V head

inline constexpr const char* fp4_fmt_name(Fp4ScaleFmt f) noexcept { return f == Fp4ScaleFmt::F16 ? "f16" : "e8m0"; }
inline constexpr const char* kv_fmt_name(KvFmt f) noexcept { return f == KvFmt::F16 ? "f16" : f == KvFmt::Q8 ? "q8_0" : "fp4"; }
inline constexpr size_t fp4_scale_size(Fp4ScaleFmt f) noexcept { return f == Fp4ScaleFmt::F16 ? 2 : 1; }

// Bytes of one row of K or of V: the scales, the codes, and both. kv_dim: values per row, a multiple of 32.
inline constexpr size_t fp4_scale_bytes(int kv_dim, Fp4ScaleFmt f) noexcept { return size_t(kv_dim) / kGroup * fp4_scale_size(f); }
inline constexpr size_t fp4_code_bytes(int kv_dim) noexcept { return size_t(kv_dim) / 2; }
inline constexpr size_t fp4_row_bytes(int kv_dim, Fp4ScaleFmt f) noexcept { return fp4_code_bytes(kv_dim) + fp4_scale_bytes(kv_dim, f); }
// K and V of `elems` values each, a multiple of 32. The counterpart of kv_pair_bytes().
inline size_t fp4_pair_bytes(size_t elems, Fp4ScaleFmt f) {
    if (elems % kGroup) throw std::invalid_argument("Muse FP4 K/V: value count not a multiple of 32");
    if (elems > std::numeric_limits<size_t>::max() / 4) throw std::overflow_error("Muse FP4 K/V: byte size overflow");
    return 2 * (elems / 2 + elems / kGroup * fp4_scale_size(f));
}
static_assert(fp4_row_bytes(32, Fp4ScaleFmt::F16) == 18 && fp4_row_bytes(32, Fp4ScaleFmt::E8M0) == 17);
static_assert(fp4_row_bytes(256, Fp4ScaleFmt::F16) == 144 && fp4_row_bytes(256, Fp4ScaleFmt::E8M0) == 136);

// SlotKvLayout for FP4: `slots` slices of kv_rows rows, padded to four. The codes of a slice start 64-byte aligned, its scales 8.
struct Fp4SlotLayout {
    int slots = 0, kv_rows = 0, kv_dim = 0;
    Fp4ScaleFmt fmt = Fp4ScaleFmt::F16;

    constexpr size_t kv_rows_pad4() const noexcept { return kv_rows > 0 ? (size_t(kv_rows) + 3) / 4 * 4 : 0; }
    // K or V alone, of one slot. Only meaningful if valid().
    constexpr size_t slot_code_bytes() const noexcept { return kv_rows_pad4() * fp4_code_bytes(kv_dim); }
    constexpr size_t slot_scale_bytes() const noexcept { return kv_rows_pad4() * fp4_scale_bytes(kv_dim, fmt); }
    constexpr bool valid() const noexcept {
        return slots >= 1 && slots <= kMaxWideSlots && kv_rows >= 1 && kv_rows <= std::numeric_limits<int>::max() - 3 && kv_dim >= 32 &&
               kv_dim % 32 == 0 && kv_rows_pad4() <= std::numeric_limits<size_t>::max() / 8 / size_t(kv_dim) / size_t(slots) &&
               slot_code_bytes() % 64 == 0 && slot_scale_bytes() % 8 == 0;
    }
    // K and V with their scales, of all slots.
    size_t total_bytes() const {
        if (!valid()) throw std::overflow_error("Muse FP4 K/V: invalid or oversized layout for slots");
        return 2 * size_t(slots) * (slot_code_bytes() + slot_scale_bytes());
    }
};

// ---- Which format a layer has -------------------------------------------------------------------------------------------------------

// The format of a layer once the switches have passed check_global_fp4(). window: 0 for a global layer.
inline constexpr KvFmt layer_kv_fmt(bool q8_kv, bool hybrid_kv, bool global_fp4, int window) noexcept {
    if (!q8_kv) return KvFmt::F16;
    if (window != 0) return hybrid_kv || global_fp4 ? KvFmt::F16 : KvFmt::Q8;
    return global_fp4 ? KvFmt::Fp4 : KvFmt::Q8;
}
// Refuses FP4 where it must not run: std::invalid_argument.
inline void check_global_fp4(bool lossless, bool q8_kv, bool global_fp4, int tp) {
    if (!global_fp4) return;
    if (!q8_kv) throw std::invalid_argument("Muse: B70_MUSE_GLOBAL_KV_FP4=1 requires --kv q8_0; --kv f16 and --mode lossless keep FP16 K/V");
    if (lossless) throw std::invalid_argument("Muse: B70_MUSE_GLOBAL_KV_FP4=1 changes the output and cannot run with --mode lossless");
    if (tp != 1) throw std::invalid_argument("Muse: B70_MUSE_GLOBAL_KV_FP4=1 requires one card");
}
// Both in one call.
inline KvFmt resolve_kv_fmt(bool lossless, bool q8_kv, bool hybrid_kv, bool global_fp4, int tp, int window) {
    check_global_fp4(lossless, q8_kv, global_fp4, tp);
    return layer_kv_fmt(q8_kv, hybrid_kv, global_fp4, window);
}

// "f16" (also null or empty) or "e8m0", in any case. Anything else: std::invalid_argument.
inline Fp4ScaleFmt parse_fp4_fmt(const char* value) {
    std::string v = value ? value : "";
    for (char& ch : v) ch = char(std::tolower(static_cast<unsigned char>(ch)));
    if (v.empty() || v == "f16") return Fp4ScaleFmt::F16;
    if (v == "e8m0") return Fp4ScaleFmt::E8M0;
    throw std::invalid_argument("Muse: B70_MUSE_GLOBAL_KV_FP4_FMT=" + v + "; f16 or e8m0 expected");
}
// Off for null, "", "0", "off" and "false"; on for "1", "on" and "true". Anything else: std::invalid_argument.
inline bool parse_fp4_switch(const char* value) {
    std::string v = value ? value : "";
    for (char& ch : v) ch = char(std::tolower(static_cast<unsigned char>(ch)));
    if (v.empty() || v == "0" || v == "off" || v == "false") return false;
    if (v == "1" || v == "on" || v == "true") return true;
    throw std::invalid_argument("Muse: B70_MUSE_GLOBAL_KV_FP4=" + v + "; 0 or 1 expected");
}
// The two switches of the environment. The format is only read when the first one is on.
inline GlobalFp4 env_global_fp4() {
    if (!parse_fp4_switch(std::getenv("B70_MUSE_GLOBAL_KV_FP4"))) return std::nullopt;
    return parse_fp4_fmt(std::getenv("B70_MUSE_GLOBAL_KV_FP4_FMT"));
}

// The host prefix cache holds the K/V as they are on the card, so its key must tell the formats apart. FP4 sets has_mtp, which Muse has no
// other use for, next to q8_kv and the hybrid bit (bit 1 of decode_wire_req): it is a hybrid cache of a third kind. Bits 2..31, the vision
// epoch, stay as they are. `Key` is b70::HostCacheKey. The scale format is fixed for the life of a graph and of its cache.
template <class Key>
inline Key fp4_hc_key_fields(Key k, bool global_fp4) noexcept {
    if (!global_fp4) return k;
    k.q8_kv = true;
    k.has_mtp = true;
    k.decode_wire_req = static_cast<decltype(k.decode_wire_req)>(static_cast<uint32_t>(k.decode_wire_req) | 2u);
    return k;
}

// ---- One block of 32 values. The same code runs on the host and in the writers, so both make the same bits ------------------------------

inline constexpr float f32_of(uint32_t u) noexcept { return std::bit_cast<float>(u); }
inline constexpr uint32_t bits_of(float x) noexcept { return std::bit_cast<uint32_t>(x); }

// The larger of a and |x|; a if x is NaN.
inline constexpr float block_amax(float x, float a) noexcept {
    const uint32_t ax = bits_of(x) & 0x7fffffffu;
    return ax <= 0x7f800000u && f32_of(ax) > a ? f32_of(ax) : a;
}
// FP16, nearest even, of x >= 0; 65504 from there on, also for Inf.
inline constexpr uint16_t half_saturated(float x) noexcept {
    const uint32_t a = bits_of(x);
    if (a >= 0x477ff000u) return 0x7bffu;                       // 65520 and above
    if (a <= 0x33000000u) return 0;                             // 2^-25 and below
    if (a < 0x38800000u) {                                      // subnormal: units of 2^-24
        const uint32_t m = (a & 0x7fffffu) | 0x800000u, shift = 126u - (a >> 23);
        const uint32_t h = m >> shift, rest = m & ((1u << shift) - 1u), half = 1u << (shift - 1u);
        return uint16_t(h + (rest > half || (rest == half && (h & 1u)) ? 1u : 0u));
    }
    const uint32_t t = a - 0x38000000u, h = t >> 13, rest = t & 0x1fffu;
    return uint16_t(h + (rest > 0x1000u || (rest == 0x1000u && (h & 1u)) ? 1u : 0u));
}
inline constexpr float half_value(uint16_t h) noexcept {
    const uint32_t sign = uint32_t(h & 0x8000u) << 16, e = (h >> 10) & 31u, m = h & 1023u;
    if (e == 0) return f32_of(sign | bits_of(float(int32_t(m)) * 0x1p-24f));
    return f32_of(sign | (e == 31u ? 0x7f800000u : (e + 112u) << 23) | m << 13);
}
// The stored scale of a block: the bits of the FP16 value, or the E8M0 code.
// Encodes amax into scale step.
//   F16 : stores half_saturated(amax * (1/12)) in integer units (may differ 0.5 ULP from /12 at ties; caps at 65504, never Inf).
//   E8M0: matches xe2_dsv41_kv_fp4.hpp e8m0_encode_floor(amax/6) for normal scales (amax/6 >= 2^-126; subnormals flush to 0 on GPU).
inline constexpr uint32_t encode_step(float amax, Fp4ScaleFmt f) noexcept {
    if (f == Fp4ScaleFmt::F16) return half_saturated(amax * (1.0f / 12.0f));
    const uint32_t a = bits_of(amax);
    if (a >= 0x7f800000u) return 254u;
    // The exponent field of amax / 6 = amax / 4 / 1.5.
    const int e = int(a >> 23) - 2 - ((a & 0x7fffffu) < 0x400000u ? 1 : 0);
    return (a >> 23) == 0u || e < 0 ? 0u : uint32_t(std::min(e + 1, 254));
}
inline constexpr float step_value(uint32_t stored, Fp4ScaleFmt f) noexcept {
    if (f == Fp4ScaleFmt::F16) return half_value(uint16_t(stored));
    const uint32_t c = stored & 255u;
    return f32_of(c < 2u ? 0x00200000u << c : (c - 1u) << 23);
}
inline constexpr uint32_t encode_value(float x, float step) noexcept {
    const uint32_t u = bits_of(x), a = u & 0x7fffffffu, sign = (u >> 28) & 8u;
    if (a > 0x7f800000u) return 0u;
    if (a == 0x7f800000u) return 7u | sign;
    if (!(step > 0.0f)) return sign;
    const float m = f32_of(a);                                  // the bounds are exact: at most four bits times those of the step
    return sign | (uint32_t(m > 0.5f * step) + uint32_t(m >= 1.5f * step) + uint32_t(m > 2.5f * step) + uint32_t(m >= 3.5f * step) +
                   uint32_t(m > 5.0f * step) + uint32_t(m >= 7.0f * step) + uint32_t(m > 10.0f * step));
}
inline constexpr int code_units(uint32_t code) noexcept {
    const uint32_t c = code & 7u, m = c < 4u ? c : (2u + (c & 1u)) << ((c >> 1) - 1u);
    return code & 8u ? -int(m) : int(m);
}
static_assert([] {
    constexpr int want[8] = {0, 1, 2, 3, 4, 6, 8, 12};
    for (uint32_t c = 0; c < 8; ++c)
        if (code_units(c) != want[c] || code_units(c | 8u) != -want[c] || encode_value(float(want[c]), 1.0f) != c) return false;
    return true;
}());

// The code of value d of a row whose codes start at `row`.
inline constexpr uint32_t fp4_code_at(const uint8_t* row, int d) noexcept {
    return (row[d / kGroup * 16 + (d & 15)] >> ((d & 16) ? 4 : 0)) & 15u;
}

// Reference for one row of K or V, all heads: kv_dim values, a multiple of 32. codes: fp4_code_bytes(kv_dim), scales:
// fp4_scale_bytes(kv_dim, f) bytes, FP16 in native byte order. The bits of QkPrepFp4Kernel for the same values.
inline void pack_fp4_row_cpu(const float* x, int kv_dim, uint8_t* codes, void* scales, Fp4ScaleFmt f) {
    if (!x || !codes || !scales || kv_dim < kGroup || kv_dim % kGroup) throw std::invalid_argument("Muse FP4 K/V: row shape");
    for (int g = 0; g < kv_dim / kGroup; ++g, x += kGroup, codes += 16) {
        float amax = 0.0f;
        for (int i = 0; i < kGroup; ++i) amax = block_amax(x[i], amax);
        const uint32_t stored = encode_step(amax, f);
        const float step = step_value(stored, f);
        for (int b = 0; b < 16; ++b) codes[b] = uint8_t(encode_value(x[b], step) | encode_value(x[b + 16], step) << 4);
        if (f == Fp4ScaleFmt::F16) {
            const uint16_t h = uint16_t(stored);
            std::memcpy(static_cast<uint8_t*>(scales) + 2 * g, &h, 2);
        } else static_cast<uint8_t*>(scales)[g] = uint8_t(stored);
    }
}
// The values units * step, in FP32. An Inf comes back as Inf from E8M0 and as 12 * 65504 from F16.
inline void unpack_fp4_row_cpu(const uint8_t* codes, const void* scales, int kv_dim, Fp4ScaleFmt f, float* out) {
    if (!codes || !scales || !out || kv_dim < kGroup || kv_dim % kGroup) throw std::invalid_argument("Muse FP4 K/V: row shape");
    for (int d = 0; d < kv_dim; ++d) {
        uint32_t stored;
        if (f == Fp4ScaleFmt::F16) {
            uint16_t h;
            std::memcpy(&h, static_cast<const uint8_t*>(scales) + 2 * (d / kGroup), 2);
            stored = h;
        } else stored = static_cast<const uint8_t*>(scales)[d / kGroup];
        out[d] = float(code_units(fp4_code_at(codes, d))) * step_value(stored, f);
    }
}

// Eight codes of a dword to int8 units: `low` gets the low nibbles of the bytes, `high` the high ones. W: uint32_t, or a vector of them;
// only operations within a nibble or without a carry out of it, so that the kernels unpack two DPAS operands in 19 operations.
template <class W>
inline __attribute__((always_inline)) void expand_nibbles(const W& w, W& low, W& high) {
    const W x = w & 0x77777777u, upper = w & 0x44444444u;       // the magnitude codes, and those of 4 and above
    const W p = w & (upper - (upper >> 2));                     // their low two bits: 4 + p, and 2 more for code 7
    const W mag = x + p + ((p << 1) & p & 0x22222222u);
    const W neg = (w & (x + 0x77777777u) & 0x88888888u) >> 3;   // 1 where the value is below 0; never for a magnitude of 0
    const W fill = (neg << 4) - neg;                            // the sign, over the nibble
    const W two = (mag ^ fill) + neg;                           // the low nibble of the two's complement
    low = (two & 0x0f0f0f0fu) | ((fill << 4) & 0xf0f0f0f0u);
    high = ((two >> 4) & 0x0f0f0f0fu) | (fill & 0xf0f0f0f0u);
}

} // namespace b70::muse::fp4kv

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
#include "muse_glimmer_fa2_128.hpp"
#include "muse_glimmer_gqa16_decode.hpp"
#include "muse_glimmer_tree.hpp"

namespace b70::muse::fp4kv {

// One layer. Codes 64-byte aligned, scales 8 (sycl::half or uint8_t, by the format). With several slots: slot 0 first.
struct Fp4Cache {
    uint8_t *k = nullptr, *k_sc = nullptr, *v = nullptr, *v_sc = nullptr;
};
inline bool fp4_cache_ok(const Fp4Cache& c) noexcept {
    const auto aligned = [](const void* p, uintptr_t n) { return p && reinterpret_cast<uintptr_t>(p) % n == 0; };
    return aligned(c.k, 64) && aligned(c.v, 64) && aligned(c.k_sc, 8) && aligned(c.v_sc, 8);
}
// Calls fn with the format as a type: fn.template operator()<F>().
template <class Fn>
inline decltype(auto) with_fmt(Fp4ScaleFmt f, Fn&& fn) {
    if (f == Fp4ScaleFmt::E8M0) return fn.template operator()<Fp4ScaleFmt::E8M0>();
    return fn.template operator()<Fp4ScaleFmt::F16>();
}

// ---- Writers --------------------------------------------------------------------------------------------------------------------------

// Where row m of a call goes: its RoPE position and its row in the cache.
struct Fp4LinearRows {
    int pos0, row0;
    int pos(int m) const { return pos0 + m; }
    size_t row(int m) const { return size_t(row0) + size_t(m); }
};
template <class Meta>                                          // TreeDeviceMeta or TreeWideDepth
struct Fp4TreeRows {
    int pos0, row0;
    Meta meta;
    int pos(int m) const { return pos0 + meta.node_depth(m); }
    size_t row(int m) const { return size_t(row0) + size_t(m); }
};
struct Fp4WideRows {
    WideSlotTable t;
    int pos(int m) const { return WideSlotTable::pick(t.pos, m); }
    size_t row(int m) const { return t.base_row(m) + size_t(WideSlotTable::pick(t.kv_pos, m)); }
};

// QkPrepKernel with an FP4 K/V write: per-head RMSNorm of Q and K, then RoPE if the layer has it, then the write. No ring twin: FP4 is for
// global layers. One 16-lane subgroup per (row, head), Q heads first; that of a K/V head also packs the matching head of V.
template <Fp4ScaleFmt F, class Rows = Fp4LinearRows>
struct QkPrepFp4Kernel {
    float *q, *k;
    const float *v, *q_norm, *k_norm;
    uint8_t *codes_k, *sc_k, *codes_v, *sc_v;
    int M, h_local, kv_local;
    float eps, theta;
    bool rope;
    Rows rows;

    static constexpr int SG = 16, D = kHeadDim, PerLane = D / SG;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<16>,
            sycl::ext::intel::experimental::grf_size<128>};
    }

    // Group g of a head: x0 and x1 are its values lane and 16 + lane, one byte. at: the head's index, row * heads + head.
    static void pack(const sycl::sub_group& sg, int lane, int g, float x0, float x1, uint8_t* codes, uint8_t* scales, size_t at) {
        const float amax = sycl::reduce_over_group(sg, block_amax(x1, block_amax(x0, 0.0f)), sycl::maximum<float>());
        const uint32_t stored = encode_step(amax, F);
        const float step = step_value(stored, F);
        codes[at * kHeadCodeBytes + size_t(g) * 16 + lane] = uint8_t(encode_value(x0, step) | encode_value(x1, step) << 4);
        if (lane != 0) return;
        if constexpr (F == Fp4ScaleFmt::F16) reinterpret_cast<uint16_t*>(scales)[at * 4 + g] = uint16_t(stored);
        else scales[at * 4 + g] = uint8_t(stored);
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int per_row = h_local + kv_local;
        // Uniform per subgroup, so the collectives below see whole subgroups.
        const int idx = static_cast<int>(it.get_group(0)) * (static_cast<int>(it.get_local_range(0)) / SG) +
                        static_cast<int>(sg.get_group_linear_id());
        if (idx >= M * per_row) return;
        const int m = idx / per_row, hh = idx % per_row;
        const bool is_q = hh < h_local;
        const int h = is_q ? hh : hh - h_local;
        float* hptr = is_q ? q + (static_cast<size_t>(m) * h_local + h) * D
                           : k + (static_cast<size_t>(m) * kv_local + h) * D;
        const float* weight = is_q ? q_norm : k_norm;
        float val[PerLane];
        float s = 0.0f;
#pragma unroll
        for (int j = 0; j < PerLane; ++j) {
            const float t = hptr[lane + SG * j];
            val[j] = t;
            s += t * t;
        }
        s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
        const float inv = sycl::rsqrt(s / static_cast<float>(D) + eps);
#pragma unroll
        for (int j = 0; j < PerLane; ++j) {
            const float w = weight ? weight[lane + SG * j] : 1.0f;
            val[j] = val[j] * inv * w;
        }
        if (rope) {
            const int pos = rows.pos(m);
#pragma unroll
            for (int j = 0; j < PerLane; ++j) {
                const int e = lane + SG * j;
                const int i = e >> 1;
                const float other = sycl::permute_group_by_xor(sg, val[j], 1);
                float freq = sycl::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(D));
                const float angle = static_cast<float>(pos) * freq;
                const float c = sycl::cos(angle);
                const float sn = sycl::sin(angle);
                const bool even = (e & 1) == 0;
                const float x0 = even ? val[j] : other;
                const float x1 = even ? other : val[j];
                val[j] = even ? (x0 * c - x1 * sn) : (x0 * sn + x1 * c);
            }
        }
#pragma unroll
        for (int j = 0; j < PerLane; ++j) hptr[lane + SG * j] = val[j];
        if (is_q) return;
        const size_t at = rows.row(m) * size_t(kv_local) + size_t(h);
        const float* vptr = v + (static_cast<size_t>(m) * kv_local + h) * D;
#pragma unroll
        for (int g = 0; g < D / kGroup; ++g) {
            pack(sg, lane, g, val[2 * g], val[2 * g + 1], codes_k, sc_k, at);
            pack(sg, lane, g, vptr[g * kGroup + lane], vptr[g * kGroup + SG + lane], codes_v, sc_v, at);
        }
    }
};
template <Fp4ScaleFmt F> using QkPrepWideFp4Kernel = QkPrepFp4Kernel<F, Fp4WideRows>;

template <class Rows>
inline sycl::event submit_qk_prep_fp4(sycl::queue& q, Fp4ScaleFmt fmt, float* qb, float* kb, const float* vb, const float* q_norm,
                                      const float* k_norm, const Fp4Cache& c, int M, int h_local, int kv_local, int head_dim, float eps,
                                      bool rope, float theta, const Rows& rows) {
    if (!q.is_in_order()) throw std::invalid_argument("Muse qk_prep_fp4 needs an in-order queue");
    if (!qb || !kb || !vb || !fp4_cache_ok(c)) throw std::invalid_argument("Muse qk_prep_fp4: buffer");
    if (head_dim != kHeadDim || M < 1 || h_local < 1 || kv_local < 1) throw std::invalid_argument("Muse qk_prep_fp4: unsupported shape");
    return with_fmt(fmt, [&]<Fp4ScaleFmt F>() {
        using Kernel = QkPrepFp4Kernel<F, Rows>;
        constexpr int WG = 8 * Kernel::SG;
        const size_t items = static_cast<size_t>(M) * (h_local + kv_local) * Kernel::SG;
        return q.parallel_for(sycl::nd_range<1>((items + WG - 1) / WG * WG, WG),
                              Kernel{qb, kb, vb, q_norm, k_norm, c.k, c.k_sc, c.v, c.v_sc, M, h_local, kv_local, eps, theta, rope, rows});
    });
}
// M rows from cache row row0 on, at RoPE positions pos0 .. (rope false: unused). qb [M, h_local, 128], kb and vb [M, kv_local, 128].
// qb and kb are normalized in place. The caller reports the event to prof_emit(), as for launch_qk_prep.
inline sycl::event launch_qk_prep_fp4(sycl::queue& q, Fp4ScaleFmt fmt, float* qb, float* kb, const float* vb, const float* q_norm,
                                      const float* k_norm, const Fp4Cache& c, int M, int h_local, int kv_local, int head_dim, float eps,
                                      bool rope, int pos0, float theta, int row0) {
    if (pos0 < 0 || row0 < 0) throw std::invalid_argument("Muse qk_prep_fp4: negative position");
    return submit_qk_prep_fp4(q, fmt, qb, kb, vb, q_norm, k_norm, c, M, h_local, kv_local, head_dim, eps, rope, theta,
                              Fp4LinearRows{pos0, row0});
}
// The same for the rows of a tree, whose RoPE position is pos0 + depth. Without RoPE it writes what launch_qk_prep_fp4 writes.
template <class Meta>
inline sycl::event launch_qk_prep_tree_fp4(sycl::queue& q, Fp4ScaleFmt fmt, float* qb, float* kb, const float* vb, const float* q_norm,
                                           const float* k_norm, const Fp4Cache& c, int M, int h_local, int kv_local, int head_dim, float eps,
                                           bool rope, int pos0, float theta, int row0, const Meta& meta) {
    if (pos0 < 0 || row0 < 0 || M > kDepthRows<Meta>) throw std::invalid_argument("Muse qk_prep_tree_fp4: unsupported shape");
    return submit_qk_prep_fp4(q, fmt, qb, kb, vb, q_norm, k_norm, c, M, h_local, kv_local, head_dim, eps, rope, theta,
                              Fp4TreeRows<Meta>{pos0, row0, meta});
}
// One row of each of up to eight slots (launch_qk_prep_wide). t: from build_wide_slot_table with swa_window 0 and the rows of a slice of
// Fp4SlotLayout::kv_rows_pad4().
inline sycl::event launch_qk_prep_wide_fp4(sycl::queue& q, Fp4ScaleFmt fmt, float* qb, float* kb, const float* vb, const float* q_norm,
                                           const float* k_norm, const Fp4Cache& c, const WideSlotTable& t, int h_local, int kv_local,
                                           int head_dim, float eps, bool rope, float theta) {
    if (t.rows < 1 || t.rows > kMaxWideSlots || t.swa_window != 0) throw std::invalid_argument("Muse qk_prep_wide_fp4: unsupported shape");
    for (int m = 0; m < t.rows; ++m)
        if (t.slot[m] < 0 || t.slot[m] >= kMaxWideSlots || t.pos[m] < 0 || t.kv_pos[m] < 0 || uint64_t(t.kv_pos[m]) >= t.kv_stride_rows)
            throw std::invalid_argument("Muse qk_prep_wide_fp4: row outside its slice");
    return submit_qk_prep_fp4(q, fmt, qb, kb, vb, q_norm, k_norm, c, t.rows, h_local, kv_local, head_dim, eps, rope, theta, Fp4WideRows{t});
}

// ---- One tile of attention: q8s8v2::tile<16, kFold> on FP4 ----------------------------------------------------------------------------
// Registers of 64 bytes at the peaks, by hand and not checked with a compiler (the accumulators are 64 throughout):
//   K   scores 16, scales 4, a block of codes 4, its operand 8, temporaries 8                       = 104, then Q 8 and products 8 = 108
//   V   P 8, scales 4, codes of P 4, a block of codes 8, its two operands 16, temporaries 8         = 112 at most

// One K/V head of a cache of two. last: the last row that may be read.
struct TileCache {
    const uint32_t* k;
    const uint8_t *v, *k_sc, *v_sc;
    int last;
    static constexpr unsigned kPitch = 2 * kHeadCodeBytes - 1;   // bytes - 1, as the 2D messages take it
};
template <Fp4ScaleFmt F>
ESIMD_INLINE TileCache tile_cache(const uint8_t* k, const uint8_t* k_sc, const uint8_t* v, const uint8_t* v_sc, int kvh, int last) SYCL_ESIMD_FUNCTION {
    const size_t codes = size_t(kvh) * kHeadCodeBytes, scales = size_t(kvh) * 4 * fp4_scale_size(F);
    return {reinterpret_cast<const uint32_t*>(k + codes), v + codes, k_sc + scales, v_sc + scales, last};
}

// The four scales of a key in one word, group 0 lowest.
template <Fp4ScaleFmt F>
struct ScaleWords {
    static constexpr bool kF16 = F == Fp4ScaleFmt::F16;
    using Word = std::conditional_t<kF16, uint64_t, uint32_t>;
    using Part = std::conditional_t<kF16, uint16_t, uint8_t>;
    static constexpr int kBits = 8 * int(sizeof(Part)), kRow = 2 * int(sizeof(Word));
    static constexpr Part kNotFinite = kF16 ? Part(0x7c00) : Part(254);
    sycl::ext::intel::esimd::simd<Word, 32> w;

    // Those of keys k0 .. k0 + 31; 0 for keys above max_k, which are not read.
    ESIMD_INLINE void load(const uint8_t* base, int k0, int max_k) SYCL_ESIMD_FUNCTION {
        namespace es = sycl::ext::intel::esimd;
        if constexpr (kF16) w = q8s8v2::scales32<16>(reinterpret_cast<const sycl::half*>(base), 16u, k0, max_k);
        else {
            const auto* p = reinterpret_cast<const uint32_t*>(base + size_t(k0) * kRow);
            if (k0 + 32 <= max_k) [[likely]] {                 // the block runs up to four bytes into key k0 + 32
                es::simd<uint32_t, 64> b = es::block_load<uint32_t, 64>(p, es::properties{es::alignment<4>});
                w = b.template select<32, 2>(0);
            } else {
                const es::simd<int32_t, 32> key(0, 1);
                const es::simd<uint32_t, 32> at(0u, uint32_t(kRow));
                w = es::gather<uint32_t, 32>(p, at, es::simd_mask<32>(key + k0 <= max_k), es::simd<uint32_t, 32>(0u));
            }
        }
    }
    // One bit per key with a scale that is Inf or NaN.
    ESIMD_INLINE uint32_t bad_keys() SYCL_ESIMD_FUNCTION {
        namespace es = sycl::ext::intel::esimd;
        auto parts = w.template bit_cast_view<Part>();
        es::simd<Part, 128> mag;
        if constexpr (kF16) mag = es::simd<Part, 128>(parts & Part(0x7fff));
        else mag = es::simd<Part, 128>(parts);
        if (!(mag >= kNotFinite).any()) [[likely]] return 0u;
        uint32_t bad = 0u;
        #pragma unroll
        for (int g = 0; g < 4; ++g) bad |= es::pack_mask<32>(es::simd_mask<32>(es::simd<Part, 32>(mag.template select<32, 4>(g)) >= kNotFinite));
        return bad;
    }
    // The steps of the group that is lowest now, for N keys from `first` on. next() moves on by a group.
    template <int N>
    ESIMD_INLINE sycl::ext::intel::esimd::simd<float, N> steps(int first) SYCL_ESIMD_FUNCTION {
        namespace es = sycl::ext::intel::esimd;
        const es::simd<Part, N> part = w.template bit_cast_view<Part>().template select<N, 4>(first * 4);
        if constexpr (kF16) {
            es::simd<Part, N> bits = part;
            return es::convert<float>(es::simd<sycl::half, N>(bits.template bit_cast_view<sycl::half>()));
        } else {
            const es::simd<uint32_t, N> c = part;
            es::simd<uint32_t, N> bits = (c - 1u) << 23;
            bits.merge(0u, c < 2u);                            // below 2^-126, which ESIMD arithmetic flushes anyway
            return bits.template bit_cast_view<float>();
        }
    }
    ESIMD_INLINE void next() SYCL_ESIMD_FUNCTION { w >>= Word(kBits); }
    ESIMD_INLINE void clear(uint32_t keys) SYCL_ESIMD_FUNCTION { w.merge(Word(0), sycl::ext::intel::esimd::unpack_mask<32>(keys)); }
};

// Prefetches one part of the 32 keys from k0 on: 0 K, 1 V (2 KiB each), 2 the scales of K, 3 those of V.
template <Fp4ScaleFmt F>
ESIMD_INLINE void prefetch_part(const TileCache& c, int part, int k0) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    namespace esx = sycl::ext::intel::experimental::esimd;
    if (k0 > c.last) return;
    if (part < 2) {
        const auto* base = part ? reinterpret_cast<const uint32_t*>(c.v) : c.k;
        esx::lsc_prefetch_2d<uint32_t, 16, 32, 1, esx::cache_hint::cached, esx::cache_hint::cached>(
            base, c.kPitch, unsigned(c.last), c.kPitch, 0, k0);
        return;
    }
    if (k0 + 32 > c.last) return;                              // else the last line may run past the cache
    constexpr int kLines = ScaleWords<F>::kRow * 32 / 64;
    const uint8_t* p = (part == 2 ? c.k_sc : c.v_sc) + size_t(k0) * ScaleWords<F>::kRow;
    es::prefetch(reinterpret_cast<const uint32_t*>(p), es::simd<uint32_t, kLines>(0u, 64u),
                 es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>});
}

// Keys k0 .. k0 + 31 for eight rows of Q, whose codes q8s8::store_q left at slm. see: one bit per key and row. A key that a row sees and
// whose scale is Inf or NaN makes the whole row NaN.
template <Fp4ScaleFmt F>
ESIMD_INLINE void tile(q8s8::Run& run, const q8s8::QSteps& q_step, uint32_t slm, const TileCache& c,
                       sycl::ext::intel::esimd::simd<uint32_t, 8> see, int k0) SYCL_ESIMD_FUNCTION {
    namespace es = sycl::ext::intel::esimd;
    namespace esx = sycl::ext::intel::experimental::esimd;
    namespace xmx = sycl::ext::intel::esimd::xmx;
    using hf = sycl::half;
    using q8s8::kQHalf;
    constexpr float kNaN = std::numeric_limits<float>::quiet_NaN();
    uint32_t bad;                                              // keys with a scale that is not finite

    es::simd<hf, 128> p[2];                                    // [row / 4][row % 4][key]
    es::simd<float, 8> rel;                                    // the largest score of the tile over that of the run
    {
        es::simd<float, 8> here, mass;
        {
            es::simd<float, 128> s[2];                         // [half of the keys][row][key]
            s[0] = 0.0f, s[1] = 0.0f;
            ScaleWords<F> sc;
            sc.load(c.k_sc, k0, c.last);
            bad = sc.bad_keys();
            if (bad) [[unlikely]] sc.clear(bad);
            const auto half = [&](int g, int h) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
                es::simd<int32_t, 128> z;
                {
                    es::simd<uint32_t, 128> b;                 // [dword of the group][key]
                    {
                        es::simd<uint32_t, 64> w = esx::lsc_load_2d<uint32_t, 4, 16, 1, true, false>(
                            c.k, c.kPitch, unsigned(c.last), c.kPitch, g * 4, k0 + h * 16);
                        #pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            es::simd<uint32_t, 32> low, high;
                            expand_nibbles(es::simd<uint32_t, 32>(w.template select<32, 1>(i * 32)), low, high);
                            b.template select<32, 1>(i * 32) = low;
                            b.template select<32, 1>(64 + i * 32) = high;
                        }
                    }
                    const es::simd<int8_t, 512> k = b.template bit_cast_view<int8_t>();
                    const uint32_t at = slm + uint32_t(g) * 2u * kQHalf;
                    {
                        const es::simd<int8_t, 256> high = es::slm_block_load<int8_t, 256>(at);
                        z = xmx::dpas<8, 8, int32_t>(k, high);
                    }
                    z <<= 8;
                    {
                        const es::simd<uint8_t, 256> low = es::slm_block_load<uint8_t, 256>(at + kQHalf);
                        z = xmx::dpas<8, 8, int32_t>(z, k, low);
                    }
                }
                const es::simd<float, 16> by_key = sc.template steps<16>(h * 16);
                const es::simd<float, 8> qst = q8s8v2::step_of(q_step, g);
                #pragma unroll
                for (int r = 0; r < 8; ++r)
                    s[h].template select<16, 1>(r * 16) += es::convert<float>(es::simd<int32_t, 16>(z.template select<16, 1>(r * 16))) *
                                                           es::simd<float, 16>(by_key * float(qst[r]));
            };
            #pragma unroll 1
            for (int g = 0; g < 4; ++g) {
                half(g, 0);
                half(g, 1);
                sc.next();
            }

            // As q8s8v2::tile with kFold.
            const auto soft = [&](auto masked) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
                const auto hide = [&](float with) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h)
                        #pragma unroll
                        for (int r = 0; r < 8; ++r)
                            s[h].template select<16, 1>(r * 16).merge(es::simd<float, 16>(with), es::unpack_mask<16>((~uint32_t(see[r]) >> (h * 16)) & 0xffffu));
                };
                if constexpr (decltype(masked)::value) hide(q8s8::kNone);
                here = q8s8v2::fold<true>(es::max<float>(s[0], s[1]));
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                        s[h].template select<16, 1>(r * 16) = es::exp2(es::simd<float, 16>(s[h].template select<16, 1>(r * 16) - float(here[r])));
                if constexpr (decltype(masked)::value) hide(0.0f);
                mass = q8s8v2::fold<false>(s[0] + s[1]);
                #pragma unroll
                for (int h = 0; h < 2; ++h)
                    #pragma unroll
                    for (int r = 0; r < 8; ++r)
                        p[r >> 2].template select<16, 1>((r & 3) * 32 + h * 16) = es::convert<hf>(es::simd<float, 16>(s[h].template select<16, 1>(r * 16)));
            };
            if ((see == 0xffffffffu).all()) soft(std::false_type{});
            else soft(std::true_type{});
        }
        es::simd<float, 8> top = run.top;
        top.merge(here, here > top);                           // not for a NaN
        rel = es::exp2(es::simd<float, 8>(here - top));
        const es::simd<float, 8> alpha = es::exp2(es::simd<float, 8>(run.top - top));
        run.sum = run.sum * alpha + mass * rel;
        run.top = top;
        if ((alpha != 1.0f).any()) {   // rare once the largest score is found
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const float f = alpha[r];
                #pragma unroll
                for (int dt = 0; dt < 8; ++dt) run.acc[dt].template select<16, 1>(r * 16) *= f;
            }
        }
    }

    ScaleWords<F> sc;
    sc.load(c.v_sc, k0, c.last);
    {
        const uint32_t bad_v = sc.bad_keys();
        if (bad_v) [[unlikely]] sc.clear(bad_v);
        bad |= bad_v;
        if (bad) [[unlikely]] run.sum.merge(kNaN, (see & bad) != 0u);
    }
    const auto group = [&](int g) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
        es::simd<uint8_t, 256> codes;                          // [row][key]
        es::simd<float, 8> step;
        {
            const es::simd<float, 32> by_key = sc.template steps<32>(0);
            sc.next();
            const auto row = [&](int r) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION -> es::simd<float, 32> {
                return es::convert<float>(es::simd<hf, 32>(p[r >> 2].template select<32, 1>((r & 3) * 32))) * by_key;
            };
            es::simd<float, 8> most;                           // each row twice in FP32, so that there is one division for all
            {
                es::simd<float, 128> a;
                #pragma unroll
                for (int r = 0; r < 8; ++r) {
                    es::simd<float, 32> v = row(r);
                    a.template select<16, 1>(r * 16) = es::max<float>(es::simd<float, 16>(v.template select<16, 1>(0)), es::simd<float, 16>(v.template select<16, 1>(16)));
                }
                most = q8s8v2::fold<true>(a);
            }
            const auto live = most > q8s8::kTiny;
            es::simd<float, 8> denom = most;
            denom.merge(1.0f, !live);
            es::simd<float, 8> mul = 255.0f / denom;
            mul.merge(0.0f, !live);                            // the codes are 0 then and the step does not matter
            step = most * (1.0f / 255.0f);
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                es::simd<float, 32> x = row(r) * float(mul[r]) + q8s8::kMagic;
                codes.template select<32, 1>(r * 32) = x.template bit_cast_view<uint8_t>().template select<32, 4>(0);
            }
            step *= rel;
        }
        es::simd<uint32_t, 128> b0, b1;                        // dimensions 0 .. 15 and 16 .. 31 of the group, [key / 4][dimension][key % 4]
        {
            es::simd<uint8_t, 512> raw = esx::lsc_load_2d<uint8_t, 16, 32, 1, false, true>(
                c.v, c.kPitch, unsigned(c.last), c.kPitch, g * 16, k0);
            es::simd<uint32_t, 128> w = raw.template bit_cast_view<uint32_t>();
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                es::simd<uint32_t, 32> low, high;
                expand_nibbles(es::simd<uint32_t, 32>(w.template select<32, 1>(i * 32)), low, high);
                b0.template select<32, 1>(i * 32) = low;
                b1.template select<32, 1>(i * 32) = high;
            }
        }
        q8s8v2::add_values(run.acc, g, es::simd<int8_t, 512>(b0.template bit_cast_view<int8_t>()),
                           es::simd<int8_t, 512>(b1.template bit_cast_view<int8_t>()), codes, step);
    };
    #pragma unroll 1
    for (int g = 0; g < 4; ++g) group(g);
}

// ---- Prompt chunks --------------------------------------------------------------------------------------------------------------------

struct Fa2Fp4Args {
    const float* Q;              // [M, 32, 128]
    Fp4Cache kv;                 // of rows 0 .. pos0 + M - 1 at least, two K/V heads
    float* out;                  // [M, 32, 128]
    int M, pos0, n_heads, n_kv_heads, swa_window;
    float scale;
};
// As fa2_128_q8_ok, but from one row on: FP4 has no other kernel for a short linear call.
inline bool fa2_128_fp4_ok(const Fa2Fp4Args& a, int head_dim) noexcept {
    const auto aligned = [](const void* p) { return p && (reinterpret_cast<uintptr_t>(p) & 63u) == 0; };
    return aligned(a.Q) && aligned(a.out) && fp4_cache_ok(a.kv) && a.M >= 1 && a.pos0 >= 0 && a.M <= (1 << 24) - 64 &&
           a.pos0 <= (1 << 24) - 64 - a.M && a.swa_window >= 0 && head_dim == kHeadDim && a.n_kv_heads == 2 && a.n_heads == 2 * kXmxRatio;
}

// EsimdFa2Attn128Q8S8V2Kernel<8, 16, kFold> on FP4. 16 KiB of SLM per work-group, no barrier.
template <Fp4ScaleFmt F>
struct EsimdFa2Attn128Fp4S8Kernel {
    static constexpr int H_WG = 8, HD = kHeadDim, BK = q8s8::kKeys, DT = HD / 16, BQ = 8;
    static_assert(H_WG * q8s8::kThreadSlm <= 32768);
    Fa2Fp4Args a;

    static sycl::nd_range<2> range(const Fa2Fp4Args& a) {
        return {{size_t((a.M + BQ - 1) / BQ) * H_WG, size_t(a.n_heads / H_WG)}, {size_t(H_WG), 1}};
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        es::slm_init<H_WG * q8s8::kThreadSlm>();

        const int blocks = (a.M + BQ - 1) / BQ;
        const int m0 = (blocks - 1 - int(it.get_group(0))) * BQ;   // the longest rows first
        const int tid = int(it.get_local_id(0));
        const int qh = int(it.get_group(1)) * H_WG + tid;
        const uint32_t slm = uint32_t(tid) * q8s8::kThreadSlm;

        const es::simd<int32_t, BQ> rows(0, 1);
        es::simd<int32_t, BQ> hi = rows + (a.pos0 + m0);
        es::simd<int32_t, BQ> lo = 0;
        if (a.swa_window > 0) lo = es::max<int32_t>(es::simd<int32_t, BQ>(hi + 1 - a.swa_window), lo);
        const int min_k = lo[0], max_k = a.pos0 + std::min(m0 + BQ, a.M) - 1;
        hi.merge(es::simd<int32_t, BQ>(-1), rows >= a.M - m0);

        const TileCache c = tile_cache<F>(a.kv.k, a.kv.k_sc, a.kv.v, a.kv.v_sc, qh / kXmxRatio, max_k);
        const unsigned q_pitch = unsigned(a.n_heads * HD) * unsigned(sizeof(float)) - 1u;
        if (tid < 4) prefetch_part<F>(c, tid, min_k);
        const q8s8::QSteps q_step = q8s8::store_q(a.Q + size_t(qh) * HD, q_pitch, unsigned(a.M - 1), m0, slm, a.scale * kLog2e);

        q8s8::Run run;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) run.acc[dt] = 0.0f;
        run.top = q8s8::kNone, run.sum = 0.0f;
        #pragma unroll 1
        for (int k0 = min_k; k0 <= max_k; k0 += BK) {
            if (tid < 4) prefetch_part<F>(c, tid, k0 + BK);
            tile<F>(run, q_step, slm, c, q8s8::keys_between(es::simd<int32_t, BQ>(lo - k0), es::simd<int32_t, BQ>(hi - k0 + 1)), k0);
        }
        q8s8::normalize(run);
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt)
            esx::lsc_store_2d<float, 16, 8>(a.out + size_t(qh) * HD, q_pitch, unsigned(a.M - 1), q_pitch, dt * 16, m0, run.acc[dt]);
    }
};

// Linear rows, any number. One launch. False: nothing was submitted (an argument that fa2_128_fp4_ok refuses, or an out-of-order queue).
[[nodiscard]] inline bool try_launch_fa2_128_fp4_s8(sycl::queue& q, const Fa2Fp4Args& a, Fp4ScaleFmt fmt, int head_dim) {
    if (!q.is_in_order() || !fa2_128_fp4_ok(a, head_dim)) return false;
    with_fmt(fmt, [&]<Fp4ScaleFmt F>() {
        using Kernel = EsimdFa2Attn128Fp4S8Kernel<F>;
        prof_emit(q.parallel_for(Kernel::range(a), Kernel{a}));
    });
    return true;
}

// ---- Prompt chunks, with the codes of up to 16384 keys at a time unpacked in the L2 ----------------------------------------------------
// Wave 2AU. The kernel above unpacks every byte of the cache again for each head of Q and each eight rows, 1024 times for 512 rows. Here
// DeqFp4ToQ8Kernel writes a slab of keys once as the int8 units and FP16 steps of Q8_0's layout, and Fa2Fp4SlabKernel runs
// q8s8v2::tile<16, kFold> on it, which has a step per 32 values as FP4 does. No value is rounded, and the tiles and their order are those of
// the kernel above, so the result has the same bits. From slab to slab the sums stay in FP32. The memory is the caller's:
//   K, V    int8  [key][2][128]      4 MiB each
//   steps   FP16  [key][2][4]        256 KiB each
//   acc     FP32  [row][32][128]     8 MiB        not normalized; one slab needs neither this nor the next
//   ms      FP32  [row][32][2]       128 KiB      the largest score, in units of ln 2, and the sum
inline constexpr int kFp4SlabKeys = 16384, kFp4SlabMinRows = 32, kFp4SlabMaxRows = 512;
inline constexpr size_t kFp4SlabCodeBytes = size_t(kFp4SlabKeys) * 2 * kHeadDim, kFp4SlabStepBytes = size_t(kFp4SlabKeys) * 2 * 4 * 2;
inline constexpr size_t kFp4SlabAccBytes = size_t(kFp4SlabMaxRows) * 2 * kXmxRatio * kHeadDim * sizeof(float);
inline constexpr size_t kFp4SlabMsBytes = size_t(kFp4SlabMaxRows) * 2 * kXmxRatio * 2 * sizeof(float);
inline constexpr size_t kFp4SlabScratchBytes = 2 * (kFp4SlabCodeBytes + kFp4SlabStepBytes) + kFp4SlabAccBytes + kFp4SlabMsBytes;
static_assert(kFp4SlabScratchBytes == 17432576u && kFp4SlabCodeBytes % 64 == 0 && kFp4SlabStepBytes % 64 == 0 && kFp4SlabAccBytes % 64 == 0);

struct DeqFp4ToQ8Args {
    const uint8_t *k, *k_sc, *v, *v_sc;                        // from the first key of the slab on
    int8_t *k_q8, *v_q8;                                       // 64-byte aligned
    sycl::half *k_step, *v_step;                               // 8-byte aligned
    int keys;
};
// Two K/V heads, FP16 scales. A key with a scale that is Inf or NaN, on either side, gets NaN for its steps of K and 0 for such steps of V: q8s8v2
// makes a whole row NaN for a NaN score that it sees, which is what tile<F> above does with such a key.
struct DeqFp4ToQ8Kernel {
    static constexpr int kWg = 8, kKeysPerItem = 16;
    DeqFp4ToQ8Args a;

    static sycl::nd_range<1> range(const DeqFp4ToQ8Args& a) {
        const size_t items = (size_t(a.keys) + kKeysPerItem - 1) / kKeysPerItem;
        return {(items + kWg - 1) / kWg * kWg, size_t(kWg)};
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    template <int N>
    static ESIMD_INLINE void codes(const uint8_t* from, int8_t* to) SYCL_ESIMD_FUNCTION {
        namespace es = sycl::ext::intel::esimd;
        es::simd<uint32_t, 32 * N> w = es::block_load<uint32_t, 32 * N>(reinterpret_cast<const uint32_t*>(from), es::properties{es::alignment<64>});
        #pragma unroll
        for (int i = 0; i < N; ++i) {
            es::simd<uint32_t, 32> low, high;
            expand_nibbles(es::simd<uint32_t, 32>(w.template select<32, 1>(i * 32)), low, high);
            es::simd<uint32_t, 64> out;                        // [head][group][low, high][4]
            #pragma unroll
            for (int g = 0; g < 8; ++g) {
                out.template select<4, 1>(g * 8) = low.template select<4, 1>(g * 4);
                out.template select<4, 1>(g * 8 + 4) = high.template select<4, 1>(g * 4);
            }
            es::block_store<uint32_t, 64>(reinterpret_cast<uint32_t*>(to) + i * 64, out, es::properties{es::alignment<64>});
        }
    }
    template <int N>
    ESIMD_INLINE void keys(int key) const SYCL_ESIMD_FUNCTION {
        namespace es = sycl::ext::intel::esimd;
        constexpr auto al = es::properties{es::alignment<8>};
        const size_t code = size_t(key) * 2 * kHeadCodeBytes, step = size_t(key) * 2;   // steps in words of four
        codes<N>(a.k + code, a.k_q8 + 2 * code);
        codes<N>(a.v + code, a.v_q8 + 2 * code);
        es::simd<uint64_t, 2 * N> ks = es::block_load<uint64_t, 2 * N>(reinterpret_cast<const uint64_t*>(a.k_sc) + step, al);
        es::simd<uint64_t, 2 * N> vs = es::block_load<uint64_t, 2 * N>(reinterpret_cast<const uint64_t*>(a.v_sc) + step, al);
        {
            auto kb = ks.template bit_cast_view<uint16_t>(), vb = vs.template bit_cast_view<uint16_t>();
            const es::simd<uint16_t, 8 * N> km = kb & uint16_t(0x7fffu), vm = vb & uint16_t(0x7fffu);
            const es::simd_mask<8 * N> v_bad = vm >= q8s8::kNotFinite, bad = (km >= q8s8::kNotFinite) | v_bad;
            if (bad.any()) [[unlikely]] {
                es::simd<uint16_t, 8 * N> f = vb;
                f.merge(uint16_t(0u), v_bad);
                vb = f;
                es::simd<uint16_t, 8 * N> one = uint16_t(0u);
                one.merge(uint16_t(0xffffu), bad);
                const es::simd<uint64_t, 2 * N> any = one.template bit_cast_view<uint64_t>().read();
                ks.merge(uint64_t(0x7e007e007e007e00ull), any != uint64_t(0u));
            }
        }
        es::block_store<uint64_t, 2 * N>(reinterpret_cast<uint64_t*>(a.k_step) + step, ks, al);
        es::block_store<uint64_t, 2 * N>(reinterpret_cast<uint64_t*>(a.v_step) + step, vs, al);
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        int key = int(it.get_global_id(0)) * kKeysPerItem;
        const int end = std::min(key + kKeysPerItem, a.keys);
        #pragma unroll 1
        for (; key + 4 <= end; key += 4) keys<4>(key);
        #pragma unroll 1
        for (; key < end; ++key) keys<1>(key);
    }
};

struct Fa2Fp4SlabArgs {
    const float* Q;                                            // [M, 32, 128]
    const int8_t *K, *V;                                       // from key `begin` on
    const sycl::half *Ksc, *Vsc;
    float *acc, *ms;                                           // read unless first, written unless last
    float* out;                                                // [M, 32, 128], written if last
    int M, pos0, n_heads, begin, end;                          // the keys of the slab. begin and, unless last, end are multiples of 32
    float scale;
    bool first, last;
};
// EsimdFa2Attn128Q8S8V2Kernel<8, 16, kFold> on the keys of one slab. 16 KiB of SLM per work-group, no barrier.
struct Fa2Fp4SlabKernel {
    static constexpr int H_WG = 8, HD = kHeadDim, BK = q8s8::kKeys, DT = HD / 16, BQ = 8;
    static_assert(H_WG * q8s8::kThreadSlm <= 32768);
    Fa2Fp4SlabArgs a;

    static sycl::nd_range<2> range(const Fa2Fp4SlabArgs& a) {
        return {{size_t((a.M + BQ - 1) / BQ) * H_WG, size_t(a.n_heads / H_WG)}, {size_t(H_WG), 1}};
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        es::slm_init<H_WG * q8s8::kThreadSlm>();

        const int blocks = (a.M + BQ - 1) / BQ;
        const int m0 = (blocks - 1 - int(it.get_group(0))) * BQ;   // the longest rows first
        const int tid = int(it.get_local_id(0));
        const int qh = int(it.get_group(1)) * H_WG + tid, kvh = qh / kXmxRatio;
        const uint32_t slm = uint32_t(tid) * q8s8::kThreadSlm;

        // Keys count from the start of the slab. Rows of Q that end before it keep what they have.
        const es::simd<int32_t, BQ> rows(0, 1);
        es::simd<int32_t, BQ> hi = rows + (a.pos0 + m0 - a.begin);
        const int max_k = std::min(a.pos0 + std::min(m0 + BQ, a.M), a.end) - 1 - a.begin;
        hi.merge(es::simd<int32_t, BQ>(-1), rows >= a.M - m0);
        if (max_k < 0 && !a.first && !a.last) return;

        const q8s8::Cache c{reinterpret_cast<const uint32_t*>(a.K + size_t(kvh) * HD), a.V + size_t(kvh) * HD, a.Ksc + size_t(kvh) * 4,
                            a.Vsc + size_t(kvh) * 4, unsigned(2 * HD) - 1u, 16u, max_k};
        const auto fetch = [&](int k0) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {   // as the Q8_0 kernel
            if (tid > 5 || k0 > max_k) return;
            if (tid > 3) {
                if (k0 + BK > max_k) return;
                const auto* p = reinterpret_cast<const uint8_t*>(tid == 4 ? c.k_sc : c.v_sc) + size_t(k0) * 16u;
                es::prefetch(reinterpret_cast<const uint32_t*>(p), es::simd<uint32_t, 8>(0u, 64u),
                             es::properties{es::cache_hint_L1<es::cache_hint::cached>, es::cache_hint_L2<es::cache_hint::cached>});
                return;
            }
            const auto* base = (tid & 2) ? reinterpret_cast<const uint32_t*>(c.v) : c.k;
            esx::lsc_prefetch_2d<uint32_t, 16, BK, 1, esx::cache_hint::cached, esx::cache_hint::cached>(
                base, c.pitch, unsigned(c.last), c.pitch, (tid & 1) * 16, k0);
        };
        fetch(0);
        const unsigned q_pitch = unsigned(a.n_heads * HD) * unsigned(sizeof(float)) - 1u, height = unsigned(a.M - 1);
        const unsigned ms_pitch = unsigned(a.n_heads * 2) * unsigned(sizeof(float)) - 1u;
        const q8s8::QSteps q_step = q8s8::store_q(a.Q + size_t(qh) * HD, q_pitch, height, m0, slm, a.scale * kLog2e);

        q8s8::Run run;
        if (a.first) {
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt) run.acc[dt] = 0.0f;
            run.top = q8s8::kNone, run.sum = 0.0f;
        } else {
            #pragma unroll
            for (int dt = 0; dt < DT; ++dt) run.acc[dt] = esx::lsc_load_2d<float, 16, 8>(a.acc + size_t(qh) * HD, q_pitch, height, q_pitch, dt * 16, m0);
            es::simd<float, BQ * 2> v = esx::lsc_load_2d<float, 2, 8>(a.ms, ms_pitch, height, ms_pitch, qh * 2, m0);
            run.top = v.template select<BQ, 2>(0);
            run.sum = v.template select<BQ, 2>(1);
        }
        #pragma unroll 1
        for (int k0 = 0; k0 <= max_k; k0 += BK) {
            fetch(k0 + BK);
            q8s8v2::tile<16, q8s8v2::kFold>(run, q_step, slm, c, q8s8::keys_between(es::simd<int32_t, BQ>(-k0), es::simd<int32_t, BQ>(hi - k0 + 1)), k0);
        }
        if (a.last) q8s8::normalize(run);
        else {
            es::simd<float, BQ * 2> v;
            v.template select<BQ, 2>(0) = run.top;
            v.template select<BQ, 2>(1) = run.sum;
            esx::lsc_store_2d<float, 2, 8>(a.ms, ms_pitch, height, ms_pitch, qh * 2, m0, v);
        }
        float* const to = (a.last ? a.out : a.acc) + size_t(qh) * HD;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) esx::lsc_store_2d<float, 16, 8>(to, q_pitch, height, q_pitch, dt * 16, m0, run.acc[dt]);
    }
};

// Whether two spans share a byte. One that runs past the end of the address space overlaps everything.
inline bool fp4_slab_overlap(const void* a, size_t an, const void* b, size_t bn) noexcept {
    const uintptr_t x = reinterpret_cast<uintptr_t>(a), y = reinterpret_cast<uintptr_t>(b), top = std::numeric_limits<uintptr_t>::max();
    if (an > top - x || bn > top - y) return true;
    return an != 0 && bn != 0 && (x < y ? y - x < an : x - y < bn);
}
inline bool fa2_128_fp4_slab_ok(const Fa2Fp4Args& a, Fp4ScaleFmt fmt, int head_dim, const void* scratch, size_t bytes) noexcept {
    if (fmt != Fp4ScaleFmt::F16 || !fa2_128_fp4_ok(a, head_dim) || a.M < kFp4SlabMinRows || a.M > kFp4SlabMaxRows || a.swa_window != 0) return false;
    if (!scratch || (reinterpret_cast<uintptr_t>(scratch) & 63u) != 0 || bytes < kFp4SlabScratchBytes) return false;
    const size_t keys = size_t(a.pos0) + size_t(a.M), qo = size_t(a.M) * size_t(a.n_heads) * kHeadDim * sizeof(float);   // no overflow: keys < 2^24
    const size_t codes = keys * fp4_code_bytes(2 * kHeadDim), scales = keys * fp4_scale_bytes(2 * kHeadDim, fmt);
    // Q may be out itself: a thread has read its rows of Q before it writes them, and only the last slab writes. Nothing else may share a byte.
    const auto clear = [&](const void* p, size_t n, bool allow_same_as_out = false) {
        return !fp4_slab_overlap(scratch, kFp4SlabScratchBytes, p, n) &&
               ((allow_same_as_out && p == a.out) || !fp4_slab_overlap(a.out, qo, p, n));
    };
    return !fp4_slab_overlap(scratch, kFp4SlabScratchBytes, a.out, qo) &&
           clear(a.Q, qo, true) && clear(a.kv.k, codes) && clear(a.kv.v, codes) &&
           clear(a.kv.k_sc, scales) && clear(a.kv.v_sc, scales);
}

// try_launch_fa2_128_fp4_s8 by slabs, with the same bits: two launches per 16384 keys, of equal size but for the last. scratch: `bytes` that nothing
// else uses until the queue is past this, kFp4SlabScratchBytes at least. False: nothing was submitted, and the kernel above can take the call.
[[nodiscard]] inline bool try_launch_fa2_128_fp4_slab(sycl::queue& q, const Fa2Fp4Args& a, Fp4ScaleFmt fmt, int head_dim, void* scratch, size_t bytes) {
    if (!q.is_in_order() || !fa2_128_fp4_slab_ok(a, fmt, head_dim, scratch, bytes)) return false;
    auto* const at = static_cast<uint8_t*>(scratch);
    auto* const kq = reinterpret_cast<int8_t*>(at);
    int8_t* const vq = kq + kFp4SlabCodeBytes;
    auto* const ks = reinterpret_cast<sycl::half*>(at + 2 * kFp4SlabCodeBytes);
    auto* const vs = reinterpret_cast<sycl::half*>(at + 2 * kFp4SlabCodeBytes + kFp4SlabStepBytes);
    auto* const acc = reinterpret_cast<float*>(at + 2 * (kFp4SlabCodeBytes + kFp4SlabStepBytes));
    float* const ms = acc + kFp4SlabAccBytes / sizeof(float);
    const int total = a.pos0 + a.M, slabs = (total + kFp4SlabKeys - 1) / kFp4SlabKeys;
    const int step = ((total + slabs - 1) / slabs + q8s8::kKeys - 1) / q8s8::kKeys * q8s8::kKeys;   // at most kFp4SlabKeys, a multiple of 32
    for (int begin = 0; begin < total; begin += step) {
        const int end = std::min(begin + step, total);
        const size_t code = size_t(begin) * fp4_code_bytes(2 * kHeadDim), scale = size_t(begin) * fp4_scale_bytes(2 * kHeadDim, fmt);
        const DeqFp4ToQ8Args d{a.kv.k + code, a.kv.k_sc + scale, a.kv.v + code, a.kv.v_sc + scale, kq, vq, ks, vs, end - begin};
        prof_emit(q.parallel_for(DeqFp4ToQ8Kernel::range(d), DeqFp4ToQ8Kernel{d}));
        const Fa2Fp4SlabArgs s{a.Q, kq, vq, ks, vs, acc, ms, a.out, a.M, a.pos0, a.n_heads, begin, end, a.scale, begin == 0, end == total};
        prof_emit(q.parallel_for(Fa2Fp4SlabKernel::range(s), Fa2Fp4SlabKernel{s}));
    }
    return true;
}

// ---- One row --------------------------------------------------------------------------------------------------------------------------

struct Gqa16M1Fp4Args {
    const float* Q;              // [32, 128]
    Fp4Cache kv;
    float *out, *ms;             // as EsimdGqa16M1S8Kernel: [head * splits + split], or the output and null for one split
    int kv_pos, lo, splits;      // keys lo .. kv_pos
    float scale;
};
// EsimdGqa16M1S8Kernel on FP4: eight query heads are the rows of a DPAS. 16 KiB of SLM per work-group, no barrier.
template <Fp4ScaleFmt F, int AHEAD = 1>
struct EsimdGqa16M1Fp4S8Kernel {
    static constexpr int kWg = 8, kWgSplits = 4, BQ = 8, HD = kHeadDim;
    static_assert(kWg * q8s8::kThreadSlm <= 32768 && AHEAD >= 0 && AHEAD <= 4);
    Gqa16M1Fp4Args a;

    static sycl::nd_range<3> range(const Gqa16M1Fp4Args& a) {
        return {{2, size_t((a.splits + kWgSplits - 1) / kWgSplits), size_t(kWg)}, {1, 1, size_t(kWg)}};
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        es::slm_init<kWg * q8s8::kThreadSlm>();
        const int kvh = int(it.get_group(0)), tid = int(it.get_local_id(2)), hg = tid & 1;
        const int sp = int(it.get_group(1)) * kWgSplits + (tid >> 1);
        if (sp >= a.splits) return;
        const size_t h0 = size_t(kvh * kXmxRatio + hg * BQ), slot = h0 * size_t(a.splits) + size_t(sp);
        const TileCache c = tile_cache<F>(a.kv.k, a.kv.k_sc, a.kv.v, a.kv.v_sc, kvh, a.kv_pos);
        const auto fetch = [&](int k0) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
            prefetch_part<F>(c, hg, k0);
            prefetch_part<F>(c, 2 + hg, k0);
        };
        const auto add = [&](q8s8::Run& run, const q8s8::QSteps& q_step, uint32_t slm, const es::simd<uint32_t, BQ>& see, int k0)
                             __attribute__((always_inline)) SYCL_ESIMD_FUNCTION { tile<F>(run, q_step, slm, c, see, k0); };
        gqa16_m1_partition<AHEAD>(a.Q + h0 * HD, a.out + slot * HD, a.ms ? a.ms + slot * 2 : nullptr, a.splits, sp, a.lo, a.kv_pos, a.scale,
                                  uint32_t(tid) * q8s8::kThreadSlm, fetch, add);
    }
};

// The FP4 counterpart of try_launch_gqa16_m1_s8, with the same arguments, splits and result.
[[nodiscard]] inline bool try_launch_gqa16_m1_fp4_s8(sycl::queue& q, GqaSplitKWorkspace& splitk_ws, const float* Q, const Fp4Cache& c, Fp4ScaleFmt fmt, float* out, int kv_pos,
                                                     int n_heads, int n_kv_heads, int head_dim, float scale, int swa_window = 0,
                                                     int force_splits = 0) {
    if (!q.is_in_order() || force_splits < 0 || force_splits > kGqa16M1MaxSplits ||
        !fa2_128_fp4_ok({Q, c, out, 1, kv_pos, n_heads, n_kv_heads, swa_window, scale}, head_dim)) return false;
    const int lo = swa_window > 0 ? std::max(0, kv_pos + 1 - swa_window) : 0;
    Gqa16M1Fp4Args a{Q, c, out, nullptr, kv_pos, lo, force_splits ? force_splits : gqa16_m1_auto_splits(kv_pos + 1 - lo), scale};
    const size_t parts = size_t(n_heads) * size_t(a.splits);
    if (a.splits > 1) {
        a.out = splitk_ws.ensure(q, parts * kGqa16RowSplitFloats);
        if (!a.out || (reinterpret_cast<uintptr_t>(a.out) & 63u) != 0) return false;
        a.ms = a.out + parts * 128;
    }
    with_fmt(fmt, [&]<Fp4ScaleFmt F>() {
        using Kernel = EsimdGqa16M1Fp4S8Kernel<F>;
        prof_emit(q.parallel_for(Kernel::range(a), Kernel{a}));
    });
    if (a.splits > 1)
        prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(n_heads) * 16, size_t(detail::kGqaSplitkNsg) * 16),
                                 detail::GqaSplitKMergeKernel<128>{a.out, a.ms, out, n_heads, a.splits}));
    return true;
}

// ---- Verification: 1 .. 32 rows, linear or a tree --------------------------------------------------------------------------------------

// EsimdGqa16SplitKQ8S8V2 on FP4. The arguments are those of gqa16_xmx_q8_prepare: K and V point to the codes, Ksc and Vsc to the scales of
// either format. 32 KiB of SLM per work-group, no barrier.
template <Fp4ScaleFmt F, bool WIDE = false>
struct MuseGqa16Fp4VerifyKernel {
    static constexpr int H_WG = 16, BQ = kXmxRows, BK = kXmxKeys, HD = kHeadDim, DT = HD / 16;
    static_assert(BK * 2 == q8s8::kKeys && H_WG * q8s8::kThreadSlm <= 32768);
    GqaXmxQ8ArgsOf<WIDE> a;

    static sycl::nd_range<3> range(const GqaXmxQ8ArgsOf<WIDE>& a) {
        return {{size_t((a.M + BQ - 1) / BQ), size_t(a.splits), size_t(a.n_heads)}, {1, 1, size_t(H_WG)}};
    }
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<3> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        namespace esx = sycl::ext::intel::experimental::esimd;
        es::slm_init<H_WG * q8s8::kThreadSlm>();

        const int rt = int(it.get_global_id(0)), sp = int(it.get_group(1)), qh = int(it.get_global_id(2));
        const int m0 = rt * BQ, tid = int(it.get_local_id(2));
        const uint32_t slm = uint32_t(tid) * q8s8::kThreadSlm;
        const TileCache c = tile_cache<F>(reinterpret_cast<const uint8_t*>(a.K), reinterpret_cast<const uint8_t*>(a.Ksc),
                                          reinterpret_cast<const uint8_t*>(a.V), reinterpret_cast<const uint8_t*>(a.Vsc), qh / kXmxRatio,
                                          a.kv_pos + a.M - 1);
        const int tiles = a.prefix + gqa16_tail_tiles<WIDE>(a.M), begin = sp * tiles / a.splits, end = (sp + 1) * tiles / a.splits;
        const auto first_key = [&](int i) SYCL_ESIMD_FUNCTION { return i >= a.prefix ? a.kv_pos + (i - a.prefix) * BK : a.lo + i * BK; };
        if (tid < 4 && begin < end) prefetch_part<F>(c, tid, first_key(begin));
        const unsigned q_pitch = unsigned(a.n_heads * HD) * unsigned(sizeof(float)) - 1u;
        const q8s8::QSteps q_step = q8s8::store_q(a.Q + size_t(qh) * HD, q_pitch, unsigned(a.M) - 1u, m0, slm, a.scale * kLog2e);

        es::simd<int32_t, BQ> lo;       // first key of each row
        es::simd<uint32_t, BQ> tail;    // rows of the call that it sees
        {
            const es::simd<uint32_t, BQ> nibble(0u, 4u);
            uint32_t nibbles;
            if constexpr (WIDE) nibbles = uint32_t(((rt & 2) ? a.depth_hi : a.depth) >> ((rt & 1) * 32));
            else nibbles = uint32_t(a.depth >> (rt * 32));
            es::simd<uint32_t, BQ> d = es::simd<uint32_t, BQ>(nibbles) >> nibble;
            d &= 15u;
            if constexpr (WIDE) d += (rt & 2) ? a.deep : 0u;
            lo = es::max<int32_t>(es::simd<int32_t, BQ>(es::simd<int32_t, BQ>(d) + a.window), es::simd<int32_t, BQ>(0));
            const auto narrow = [&]() __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
                es::simd<uint64_t, 2> w;
                w[0] = (rt & 1) ? a.see2 : a.see0;
                w[1] = (rt & 1) ? a.see3 : a.see1;
                tail = w.template bit_cast_view<uint16_t>();
            };
            if constexpr (WIDE) {
                if ((rt & 2) == 0) narrow();
                else {
                    es::simd<uint64_t, 4> w;
                    w[0] = (rt & 1) ? a.wsee4 : a.wsee0;
                    w[1] = (rt & 1) ? a.wsee5 : a.wsee1;
                    w[2] = (rt & 1) ? a.wsee6 : a.wsee2;
                    w[3] = (rt & 1) ? a.wsee7 : a.wsee3;
                    tail = w.template bit_cast_view<uint32_t>();
                }
            } else narrow();
        }

        q8s8::Run run;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt) run.acc[dt] = 0.0f;
        run.top = q8s8::kNone, run.sum = 0.0f;
        #pragma unroll 1
        for (int i = begin; i < end;) {
            const bool is_tail = i >= a.prefix;
            const bool pair = i + 1 < end && (is_tail || i + 1 < a.prefix);
            const int k0 = first_key(i);
            es::simd<uint32_t, BQ> see;
            if (is_tail) see = tail >> uint32_t((i - a.prefix) * BK);
            else see = q8s8::keys_between(es::simd<int32_t, BQ>(lo - k0), es::simd<int32_t, BQ>(a.kv_pos - k0));
            if (!pair) see &= 0xffffu;
            i += pair ? 2 : 1;
            if (tid < 4 && i < end) prefetch_part<F>(c, tid, first_key(i));
            tile<F>(run, q_step, slm, c, see, k0);
        }

        if (a.splits == 1) q8s8::normalize(run);
        // As EsimdGqa16SplitKQ8S8V2: the merge drops a sum that is NaN.
        es::simd<float, BQ> top_out = run.top * kLn2, sum_out = run.sum;
        if (a.splits > 1) {
            const es::simd_mask<BQ> bad_sum = run.sum != run.sum;
            if (bad_sum.any()) [[unlikely]] {
                top_out.merge(std::numeric_limits<float>::infinity(), bad_sum);
                sum_out.merge(1.0f, bad_sum);
                #pragma unroll
                for (int r = 0; r < BQ; ++r)
                    if (bad_sum[r])
                        #pragma unroll
                        for (int dt = 0; dt < DT; ++dt) run.acc[dt].template select<16, 1>(r * 16) = std::numeric_limits<float>::quiet_NaN();
            }
        }
        const unsigned o_pitch = unsigned(a.n_heads * HD) * unsigned(sizeof(float)) * unsigned(a.splits) - 1u;
        #pragma unroll
        for (int dt = 0; dt < DT; ++dt)
            esx::lsc_store_2d<float, 16, BQ>(a.out + size_t(qh * a.splits + sp) * HD, o_pitch, unsigned(a.M) - 1u, o_pitch, dt * 16, m0, run.acc[dt]);
        if (a.splits > 1) {
            es::simd<float, BQ * 2> v;
            v.template select<BQ, 2>(0) = top_out;
            v.template select<BQ, 2>(1) = sum_out;
            const unsigned pitch = unsigned(a.n_heads * 2) * unsigned(sizeof(float)) * unsigned(a.splits) - 1u;
            esx::lsc_store_2d<float, 2, BQ>(a.ms, pitch, unsigned(a.M) - 1u, pitch, (qh * a.splits + sp) * 2, m0, v);
        }
    }
};

template <bool WIDE, class Meta>
[[nodiscard]] inline bool try_launch_gqa16_fp4_verify_as(sycl::queue& q, GqaSplitKWorkspace& splitk_ws, const float* Q, const Fp4Cache& c, Fp4ScaleFmt fmt, float* out, int M,
                                                         int kv_pos, int n_heads, int n_kv_heads, int head_dim, float scale, int swa_window,
                                                         const Meta* meta, const GqaGateQuant& gq, bool* merged) {
    GqaXmxQ8ArgsOf<WIDE> a;
    const GqaQ8Cache planes{reinterpret_cast<const int8_t*>(c.k), reinterpret_cast<const sycl::half*>(c.k_sc),
                            reinterpret_cast<const int8_t*>(c.v), reinterpret_cast<const sycl::half*>(c.v_sc)};
    if (!q.is_in_order() || n_kv_heads != 2 || !fp4_cache_ok(c) ||
        !gqa16_xmx_q8_prepare<WIDE>(a, Q, planes, out, M, kv_pos, n_heads, n_kv_heads, head_dim, scale, swa_window, meta))
        return false;
    const size_t rows = size_t(M), heads = size_t(n_heads), parts = rows * heads * size_t(a.splits);
    a.out = out, a.ms = nullptr;
    if (a.splits > 1) {
        a.out = splitk_ws.ensure(q, parts * kGqa16RowSplitFloats);
        if (!a.out || (reinterpret_cast<uintptr_t>(a.out) & 63u) != 0) return false;
        a.ms = a.out + parts * 128;
    }
    if (merged) *merged = false;
    with_fmt(fmt, [&]<Fp4ScaleFmt F>() {
        using Kernel = MuseGqa16Fp4VerifyKernel<F, WIDE>;
        prof_emit(q.parallel_for(Kernel::range(a), Kernel{a}));
    });
    if (a.splits > 1) {
        if (merged && gq.rec &&
            (gq.kq_layout ? try_gqa16_merge_gate_kq_quant(q, a.out, a.ms, M, a.splits, gq.gate, gq.rec, gq.cap, gq.kq_p32)
                          : try_gqa16_merge_gate_quant(q, a.out, a.ms, M, a.splits, gq))) {
            *merged = true;
            return true;
        }
        prof_emit(q.parallel_for(sycl::nd_range<1>(rows * heads * 16, size_t(detail::kGqaSplitkNsg) * 16),
                                 detail::GqaSplitKMergeKernel<128>{a.out, a.ms, out, n_heads, a.splits}));
    }
    return true;
}
// 1 .. 16 rows that all follow the same kv_pos keys: a tree, or linear with meta null. False: nothing was submitted, and FP4 has no other
// kernel for a tree. gq, merged: as try_launch_muse_gqa16_xmx_q8; *merged true: the records took the place of `out`.
[[nodiscard]] inline bool try_launch_muse_gqa16_fp4_verify(sycl::queue& q, GqaSplitKWorkspace& splitk_ws, const float* Q, const Fp4Cache& c, Fp4ScaleFmt fmt, float* out, int M,
                                                           int kv_pos, int n_heads, int n_kv_heads, int head_dim, float scale, int swa_window,
                                                           const TreeDeviceMeta* meta, const GqaGateQuant& gq = {}, bool* merged = nullptr) {
    return try_launch_gqa16_fp4_verify_as<false>(q, splitk_ws, Q, c, fmt, out, M, kv_pos, n_heads, n_kv_heads, head_dim, scale, swa_window, meta, gq, merged);
}
// 17 .. 32 rows.
[[nodiscard]] inline bool try_launch_muse_gqa16_fp4_verify_wide(sycl::queue& q, GqaSplitKWorkspace& splitk_ws, const float* Q, const Fp4Cache& c, Fp4ScaleFmt fmt, float* out,
                                                                int M, int kv_pos, int n_heads, int n_kv_heads, int head_dim, float scale,
                                                                int swa_window, const TreeWideMeta* meta, const GqaGateQuant& gq = {},
                                                                bool* merged = nullptr) {
    return try_launch_gqa16_fp4_verify_as<true>(q, splitk_ws, Q, c, fmt, out, M, kv_pos, n_heads, n_kv_heads, head_dim, scale, swa_window, meta, gq, merged);
}

// ---- One row of each of up to eight slots ---------------------------------------------------------------------------------------------

struct Gqa16WideFp4Args {
    const float* Q;              // [rows, 32, 128]
    Fp4Cache kv;                 // slot 0 first
    float *out, *ms;             // MuseGqa16WidePartKernel's layout
    float scale;
    WideSlotTable t;
};
// Every (row, split) is a partition of a one-row step on the row's own slice, as in EsimdGqa16M1Fp4S8Kernel, with the split counts of the
// table. A short row, whose partitions are key stripes in the FP16 and Q8_0 kernels, gets the same number of them here as runs of tiles;
// most are then empty. Work-group: one partition, two K/V heads of two head groups. 8 KiB of SLM, no barrier.
template <Fp4ScaleFmt F>
struct MuseGqa16WideFp4Kernel {
    static constexpr int kWg = 4, BQ = 8, HD = kHeadDim, kHeads = 2 * kXmxRatio;
    Gqa16WideFp4Args a;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        namespace es = sycl::ext::intel::esimd;
        es::slm_init<kWg * q8s8::kThreadSlm>();
        const uint32_t part = uint32_t(it.get_group(0));
        const int tid = int(it.get_local_id(0)), kvh = tid >> 1, hg = tid & 1, h0 = kvh * kXmxRatio + hg * BQ;
        const int m = a.t.row_of_split(part);
        const int splits = int(WideSlotTable::pick(a.t.row_splits, m)), off = int(WideSlotTable::pick(a.t.row_split_off, m));
        const int kv_pos = WideSlotTable::pick(a.t.kv_pos, m), sp = int(part) - off;
        const size_t slot = size_t(off) * kHeads + size_t(h0) * size_t(splits) + size_t(sp), base = a.t.base_row(m);
        constexpr size_t kCodes = 2 * kHeadCodeBytes, kScales = ScaleWords<F>::kRow;
        const TileCache c = tile_cache<F>(a.kv.k + base * kCodes, a.kv.k_sc + base * kScales, a.kv.v + base * kCodes, a.kv.v_sc + base * kScales,
                                          kvh, kv_pos);
        const auto fetch = [&](int k0) __attribute__((always_inline)) SYCL_ESIMD_FUNCTION {
            prefetch_part<F>(c, hg, k0);
            prefetch_part<F>(c, 2 + hg, k0);
        };
        const auto add = [&](q8s8::Run& run, const q8s8::QSteps& q_step, uint32_t slm, const es::simd<uint32_t, BQ>& see, int k0)
                             __attribute__((always_inline)) SYCL_ESIMD_FUNCTION { tile<F>(run, q_step, slm, c, see, k0); };
        gqa16_m1_partition<1>(a.Q + (size_t(m) * kHeads + size_t(h0)) * HD, a.out + slot * HD, a.ms + slot * 2, splits, sp, 0, kv_pos, a.scale,
                              uint32_t(tid) * q8s8::kThreadSlm, fetch, add);
    }
};

// launch_muse_gqa16_wide for FP4. Q and out [rows, 32, 128]. t: from build_wide_slot_table with swa_window 0. Two launches; throws before
// it submits.
inline void launch_muse_gqa16_wide_fp4(sycl::queue& q, GqaSplitKWorkspace& splitk_ws, const float* Q, const Fp4Cache& c, Fp4ScaleFmt fmt, float* out, const WideSlotTable& t,
                                       int n_heads, int n_kv_heads, int head_dim, float scale) {
    if (!q.is_in_order()) throw std::invalid_argument("Muse gqa16_wide_fp4 needs an in-order queue");
    if (t.rows < 1 || t.rows > kMaxWideSlots || t.swa_window != 0 || t.scratch_floats(n_heads) > detail::kGqaSplitkRowCapFloats)
        throw std::invalid_argument("Muse gqa16_wide_fp4: unsupported shape");
    size_t sum = 0;
    for (int m = 0; m < kMaxWideSlots; ++m) {
        if (size_t(t.row_split_off[m]) != sum) throw std::invalid_argument("Muse gqa16_wide_fp4: slot table");
        if (m >= t.rows) continue;
        if (t.slot[m] < 0 || t.slot[m] >= kMaxWideSlots || t.row_splits[m] < 1 || t.row_splits[m] > uint32_t(detail::kGqaSplitkMaxSplits) ||
            uint64_t(uint32_t(t.kv_pos[m])) >= t.kv_stride_rows ||
            !fa2_128_fp4_ok({Q, c, out, 1, t.kv_pos[m], n_heads, n_kv_heads, 0, scale}, head_dim))
            throw std::invalid_argument("Muse gqa16_wide_fp4: buffer or row");
        sum += t.row_splits[m];
    }
    if (sum != size_t(t.total_splits)) throw std::invalid_argument("Muse gqa16_wide_fp4: slot table");

    float* const po = splitk_ws.ensure(q, t.scratch_floats(n_heads));
    if (!po || (reinterpret_cast<uintptr_t>(po) & 63u) != 0) throw std::runtime_error("Muse gqa16_wide_fp4: no scratch");
    float* const ms = po + size_t(t.total_splits) * n_heads * 128;
    with_fmt(fmt, [&]<Fp4ScaleFmt F>() {
        using Kernel = MuseGqa16WideFp4Kernel<F>;
        prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(t.total_splits) * Kernel::kWg, size_t(Kernel::kWg)),
                                 Kernel{{Q, c, po, ms, scale, t}}));
    });
    constexpr int kMerge = MuseGqa16WideMergeKernel::NSG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(t.rows) * ((n_heads + kMerge - 1) / kMerge) * kMerge * 16, kMerge * 16),
                             MuseGqa16WideMergeKernel{po, ms, out, t, n_heads}));
}

// ---- The accepted path of a tree ------------------------------------------------------------------------------------------------------

// One FP4 layer. Only these are in the list: the FP16 layers go to launch_compact_muse_kv_path<false> with MuseLayerKvDesc as before.
struct MuseLayerFp4KvDesc {
    uint8_t *k, *k_sc, *v, *v_sc;
};

// CompactMuseKvPathKernel for FP4: one subgroup per (layer, K/V head), a dword of codes per lane; the first lanes also own the scales. The
// rows of a path are strictly increasing from 0, so copying them in order is safe in place.
template <Fp4ScaleFmt F>
struct CompactMuseKvPathFp4Kernel {
    const MuseLayerFp4KvDesc* descs;
    int kv_heads, pos, count;
    TreePathRows path;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<16>,
            sycl::ext::intel::experimental::grf_size<128>};
    }
    void operator()(sycl::nd_item<1> it) const {
        constexpr int kScWords = int(fp4_scale_size(F));        // dwords per head
        const int idx = int(it.get_group(0)), head = idx % kv_heads;
        const int lane = int(it.get_sub_group().get_local_linear_id());
        const auto& w = descs[idx / kv_heads];
        auto *k = reinterpret_cast<uint32_t*>(w.k), *v = reinterpret_cast<uint32_t*>(w.v);
        auto *ks = reinterpret_cast<uint32_t*>(w.k_sc), *vs = reinterpret_cast<uint32_t*>(w.v_sc);
        for (int j = 1; j < count; ++j) {
            const size_t src = size_t(pos + path.at(j)) * kv_heads + head, dst = size_t(pos + j) * kv_heads + head;
            k[dst * 16 + lane] = k[src * 16 + lane];
            v[dst * 16 + lane] = v[src * 16 + lane];
            if (lane < kScWords) {
                ks[dst * kScWords + lane] = ks[src * kScWords + lane];
                vs[dst * kScWords + lane] = vs[src * kScWords + lane];
            }
        }
    }
};

// Moves rows pos + path_rows[j] to pos + j in every layer of the list (device or shared memory). path_rows[0] is 0.
inline void launch_compact_muse_kv_path_fp4(sycl::queue& q, Fp4ScaleFmt fmt, const MuseLayerFp4KvDesc* descs, int n_layers, int kv_heads,
                                            int pos, const int* path_rows, int count) {
    if (!q.is_in_order() || !descs || n_layers < 1 || kv_heads < 1 || pos < 0 || pos > std::numeric_limits<int>::max() - df2::kVerifyTreeMaxRows ||
        size_t(n_layers) * size_t(kv_heads) > size_t(std::numeric_limits<int>::max()) / 16)
        throw std::invalid_argument("Muse: invalid arguments to FP4 KV compaction");
    const auto path = tree_path_rows(path_rows, count);
    if (count == 1) return;
    with_fmt(fmt, [&]<Fp4ScaleFmt F>() {
        prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(n_layers) * size_t(kv_heads) * 16, 16),
                                 CompactMuseKvPathFp4Kernel<F>{descs, kv_heads, pos, count, path}));
    });
}

} // namespace b70::muse::fp4kv
#endif
