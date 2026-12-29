#pragma once
// Muse Glimmer 1.5 on one card, --slots 2..16: one token of up to sixteen independent sequences per step.
//
// Every slot owns a slice of each layer's K/V buffer. A step of B rows then differs from a verification step of B rows only
// where a row meets its history: the slice, the RoPE position and the ring row. That is QkPrepWideKernel and the attention
// below. Everything else is the shared code of the graph.
//
// Bits (Lossless FP16): a row matches a one-row Lossless decode step on its own cache, whatever the other rows are.
//   (Balanced/Speed M=1 may use XMX / Schedule::Wide / KQ M=4 thresholds; qualify those modes separately.)
//   - QkPrepWideKernel repeats QkPrepKernel (FP16), or launch_head_rmsnorm + launch_rope + launch_kv_write_q8 + the ring mirror.
//   - Rows of 128 keys and more repeat MuseGqa16PartKernel under Schedule::Serial and GqaSplitKMergeKernel<128>, keeping all
//     32 partitions across B=1..16 for 32 heads (0-ULP identical to a one-row step; slots_==16 reserves +128 KiB Muse-local scratch).
//   - Shorter ones, which those refuse, repeat launch_gqa_attn_kernel<Q8, 16, false>: 16 interleaved key stripes. The stripes
//     take the place of the splits, so rows of both kinds share a launch. With B70_GQA_SPLITK=0 every row is of this kind.
// The host part needs no SYCL (B70_SHARED_HOST_ONLY).
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <type_traits>

namespace b70::muse {

inline constexpr int kMaxWideSlots = 16;
inline constexpr int kWideHeadDim = 128;
inline constexpr int kWideStripes = 16;                         // of a short row
inline constexpr int kWideShortKeys = 128;                      // rows with fewer keys are short
inline constexpr size_t kWideRowSplitFloats = 128 + 2;          // kGqa16RowSplitFloats
inline constexpr size_t kWideScratchFloats =
    size_t(kMaxWideSlots) * 32u * 32u * kWideRowSplitFloats;   // 2,129,920 floats (+128 KiB over 2 Mi floats / 8 MiB for slots_==16)

// The K/V of one layer: `slots` slices of kv_rows_pad4() rows, one behind the other. Four rows of 256 values have 64 bytes of
// Q8_0 scales, so every slice starts as aligned as the buffer.
struct SlotKvLayout {
    int slots = 0, kv_rows = 0, kv_dim = 0;
    bool q8 = false;

    constexpr size_t kv_rows_pad4() const noexcept { return kv_rows > 0 ? (size_t(kv_rows) + 3) / 4 * 4 : 0; }
    // K or V alone, of one slot. Only meaningful if valid().
    constexpr size_t slot_kv_elems() const noexcept { return kv_rows_pad4() * size_t(kv_dim); }
    constexpr size_t slot_sc_elems() const noexcept { return q8 ? slot_kv_elems() / 32 : 0; }
    constexpr size_t slot_sc_bytes() const noexcept { return slot_sc_elems() * sizeof(uint16_t); }
    constexpr size_t slot_side_bytes() const noexcept {
        return slot_kv_elems() * (q8 ? sizeof(int8_t) : sizeof(uint16_t)) + slot_sc_bytes();
    }
    // K or V alone, of all slots.
    constexpr size_t total_kv_elems() const noexcept { return size_t(slots) * slot_kv_elems(); }
    constexpr size_t total_sc_elems() const noexcept { return size_t(slots) * slot_sc_elems(); }

    constexpr bool valid() const noexcept {
        if (slots < 1 || slots > kMaxWideSlots || kv_rows < 1 || kv_rows > std::numeric_limits<int>::max() - 3 ||
            kv_dim < 32 || kv_dim % 32) return false;
        // Two sides of at most two bytes and a sixteenth per value: eight bytes each are a safe bound.
        if (kv_rows_pad4() > std::numeric_limits<size_t>::max() / 8 / size_t(kv_dim) / size_t(slots)) return false;
        return !q8 || slot_sc_bytes() % 64 == 0;
    }
    // K and V with their scales, of all slots.
    size_t total_bytes() const {
        if (!valid()) throw std::overflow_error("Muse: invalid or oversized K/V layout for slots");
        return 2 * size_t(slots) * slot_side_bytes();
    }
    static size_t total_bytes(int slots, int kv_rows, int kv_dim, bool q8) {
        return SlotKvLayout{slots, kv_rows, kv_dim, q8}.total_bytes();
    }
};

// Checks a step before anything changes. slot_pos: the tokens that each of the `slots` slots holds. A row may continue its slot,
// rewrite an earlier position, or restart it at 0. Token values are the graph's to check.
inline bool validate_wide_batch(int slots, int ctx, const int* slot_pos, const int* tokens, const int* slot_ids,
                                const int* pos_arr, int B, const char** err = nullptr) {
    const auto fail = [&](const char* why) {
        if (err) *err = why;
        return false;
    };
    if (err) *err = nullptr;
    if (slots < 1 || slots > kMaxWideSlots) return fail("slot count outside 1..16");
    if (ctx < 1) return fail("no context");
    if (B <= 0 || B > slots) return fail("batch size outside 1..slots");
    if (!slot_pos || !tokens || !slot_ids || !pos_arr) return fail("null batch buffer");
    uint32_t seen = 0;
    for (int b = 0; b < B; ++b) {
        const int s = slot_ids[b], p = pos_arr[b];
        if (s < 0 || s >= slots) return fail("slot out of range");
        if (seen >> s & 1u) return fail("duplicate slot");
        seen |= 1u << s;
        if (p < 0 || p >= ctx) return fail("position outside the context");
        if (p != 0 && p > slot_pos[s]) return fail("position beyond the tokens of the slot");
    }
    return true;
}

// detail::gqa_splitk_row_splits(row_len, n_heads, 128) for host-only builds. The device part checks that they agree.
inline constexpr int wide_serial_splits(int row_len, int n_heads) noexcept {
    if (row_len < kWideShortKeys || n_heads <= 0) return 0;
    const size_t floats = size_t(n_heads) * kWideRowSplitFloats;
    if (floats > kWideScratchFloats) return 0;
    const int groups = (n_heads + 7) / 8;
    int splits = std::min(32, std::max(1, (128 + groups - 1) / groups));
    splits = std::min(splits, std::max(1, row_len / 64));
    return std::max(1, std::min(splits, int(kWideScratchFloats / floats)));
}

// The rows of a step for the layers of one kind (full attention, or sliding window), by value in the kernels. Entries from `rows`
// on are not rows: row_split_off is total_splits there, everything else 0.
// Kernels read the arrays through pick() alone. A variable subscript makes IGC copy the functor to private memory.
struct WideSlotTable {
    int32_t slot[kMaxWideSlots];
    int32_t pos[kMaxWideSlots];              // logical: RoPE
    int32_t kv_pos[kMaxWideSlots];           // row in the slice, where K/V goes and the history ends: pos, or the ring row
    uint32_t row_splits[kMaxWideSlots];      // partitions of the row, for each head
    uint32_t row_split_off[kMaxWideSlots];   // the sum of those before it
    uint32_t total_splits;
    uint32_t striped;                        // bit per row: its partitions are the kWideStripes key stripes of a short row
    int32_t rows;
    int32_t swa_window;                      // 0: full attention
    uint64_t kv_stride_rows;                 // rows of a slice. Its scales follow: kv_dim / 32 per row

    template <class T>
    static constexpr T pick(const T (&a)[kMaxWideSlots], int i) noexcept {
        T v = a[0];
        v = i == 1 ? a[1] : v;
        v = i == 2 ? a[2] : v;
        v = i == 3 ? a[3] : v;
        v = i == 4 ? a[4] : v;
        v = i == 5 ? a[5] : v;
        v = i == 6 ? a[6] : v;
        v = i == 7 ? a[7] : v;
        v = i == 8 ? a[8] : v;
        v = i == 9 ? a[9] : v;
        v = i == 10 ? a[10] : v;
        v = i == 11 ? a[11] : v;
        v = i == 12 ? a[12] : v;
        v = i == 13 ? a[13] : v;
        v = i == 14 ? a[14] : v;
        v = i == 15 ? a[15] : v;
        return v;
    }
    // The row of partition s, s < total_splits.
    constexpr int row_of_split(uint32_t s) const noexcept {
        return int(s >= row_split_off[1]) + int(s >= row_split_off[2]) + int(s >= row_split_off[3]) + int(s >= row_split_off[4]) +
               int(s >= row_split_off[5]) + int(s >= row_split_off[6]) + int(s >= row_split_off[7]) + int(s >= row_split_off[8]) +
               int(s >= row_split_off[9]) + int(s >= row_split_off[10]) + int(s >= row_split_off[11]) + int(s >= row_split_off[12]) +
               int(s >= row_split_off[13]) + int(s >= row_split_off[14]) + int(s >= row_split_off[15]);
    }
    // First physical row of the slice of row m.
    constexpr size_t base_row(int m) const noexcept { return size_t(pick(slot, m)) * size_t(kv_stride_rows); }
    constexpr size_t scratch_floats(int n_heads) const noexcept { return size_t(total_splits) * size_t(n_heads) * kWideRowSplitFloats; }
};
static_assert(std::is_trivially_copyable_v<WideSlotTable> && std::is_standard_layout_v<WideSlotTable>);
static_assert(sizeof(WideSlotTable) == 344);

// kv_pos: `pos` itself for full attention, gemma4_ring::translate() of it for the ring. splitk: detail::gqa_splitk_enabled().
// Rows get the partitions of a one-row step, wide_serial_splits(), as long as B times as many fit in the scratch.
// For 32 heads kWideScratchFloats holds 512 partitions per head: all B=1..16 rows keep their full at most 32 (16 * 32 = 512),
// matching a one-row step bit-for-bit. MuseGlimmerGraph reserves kWideScratchFloats only when slots_ == 16 (+128 KiB), keeping
// slots_ <= 15 at 0 B extra VRAM. Higher head counts still fail closed or cap cleanly via per_row_cap.
// The kWideStripes stripes of a short row are never capped: each is a fixed set of keys, and one less would leave keys out.
// False, with `err`: the table is unchanged.
inline bool build_wide_slot_table(WideSlotTable& table, const int* slot_ids, const int* pos_arr, const int* kv_pos, int B,
                                  int n_heads, int swa_window, size_t kv_stride_rows, bool splitk = true, const char** err = nullptr) {
    const auto fail = [&](const char* why) {
        if (err) *err = why;
        return false;
    };
    if (err) *err = nullptr;
    if (!slot_ids || !pos_arr || !kv_pos) return fail("null slot table input");
    if (B < 1 || B > kMaxWideSlots || n_heads < 1 || n_heads > 1024 || swa_window < 0 || kv_stride_rows < 1 ||
        kv_stride_rows > size_t(std::numeric_limits<int>::max())) return fail("slot table shape");
    WideSlotTable t{};
    t.rows = B;
    t.swa_window = swa_window;
    t.kv_stride_rows = kv_stride_rows;
    const int per_row_cap = std::max(1, int((kWideScratchFloats / (size_t(n_heads) * kWideRowSplitFloats)) / size_t(B)));
    uint32_t seen = 0;
    for (int b = 0; b < B; ++b) {
        const int s = slot_ids[b];
        if (s < 0 || s >= kMaxWideSlots || (seen >> s & 1u)) return fail("slot out of range or twice");
        seen |= 1u << s;
        if (pos_arr[b] < 0 || kv_pos[b] < 0 || size_t(kv_pos[b]) >= kv_stride_rows) return fail("row outside its slice");
        const int end = kv_pos[b] + 1, len = swa_window > 0 ? std::min(end, swa_window) : end;
        int splits = splitk ? wide_serial_splits(len, n_heads) : 0;
        if (!splits) {
            t.striped |= 1u << b;
            splits = std::min(kWideStripes, len);
        } else {
            splits = std::min(splits, per_row_cap);
        }
        t.slot[b] = s;
        t.pos[b] = pos_arr[b];
        t.kv_pos[b] = kv_pos[b];
        t.row_splits[b] = uint32_t(splits);
        t.row_split_off[b] = t.total_splits;
        t.total_splits += uint32_t(splits);
    }
    for (int b = B; b < kMaxWideSlots; ++b) t.row_split_off[b] = t.total_splits;
    if (t.scratch_floats(n_heads) > kWideScratchFloats) return fail("split-K scratch too small");
    table = t;
    return true;
}

} // namespace b70::muse

#if !defined(B70_SHARED_HOST_ONLY) && !defined(B70_XE_LPG)
#include "muse_glimmer_fused.hpp"
#include "muse_glimmer_gqa16_decode.hpp"

#include <cmath>
#include <cstring>

namespace b70::muse {

static_assert(kWideRowSplitFloats == kGqa16RowSplitFloats && kWideScratchFloats >= detail::kGqaSplitkRowCapFloats);
static_assert([] {
    for (const int heads : {8, 16, 32, 64})
        for (int len = 0; len <= 2200; ++len)
            if (wide_serial_splits(len, heads) != detail::gqa_splitk_row_splits(len, heads, 128)) return false;
    return true;
}());

// The buffers of a layer, slot 0 first: FP16 or Q8_0, the others null.
struct WideKv {
    sycl::half *k_f16 = nullptr, *v_f16 = nullptr;
    int8_t* k_q8 = nullptr;
    sycl::half* k_sc = nullptr;
    int8_t* v_q8 = nullptr;
    sycl::half* v_sc = nullptr;
};
template <bool Q8_KV>
inline bool wide_kv_ok(const WideKv& kv) noexcept {
    const auto aligned = [](const void* p, uintptr_t n) { return p && reinterpret_cast<uintptr_t>(p) % n == 0; };
    return Q8_KV ? aligned(kv.k_q8, 8) && aligned(kv.v_q8, 8) && aligned(kv.k_sc, 2) && aligned(kv.v_sc, 2)
                 : aligned(kv.k_f16, 16) && aligned(kv.v_f16, 16);
}

// QkPrepKernel with a slice, a RoPE position and a K/V row for every row. One 16-lane subgroup per (row, head).
template <bool Q8_KV>
struct QkPrepWideKernel {
    float *q, *k;
    const float *v, *q_norm, *k_norm;
    sycl::half *k_f16, *v_f16;
    int8_t* k_q8;
    sycl::half* k_sc;
    int8_t* v_q8;
    sycl::half* v_sc;
    WideSlotTable t;
    int h_local, kv_local, cap;
    float eps, theta;
    bool rope;

    static constexpr int SG = 16, D = kWideHeadDim, PerLane = D / SG;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<16>,
            sycl::ext::intel::experimental::grf_size<128>};
    }

    // launch_kv_write_q8 for block b of a head: x0 and x1 are values lane and 16 + lane of its 32.
    static void quant(const sycl::sub_group& sg, int lane, int b, float x0, float x1, int8_t* codes, sycl::half* scales,
                      size_t at, size_t twin, bool mirror) {
        float amax = 0.0f;
        const float a0 = sycl::fabs(x0), a1 = sycl::fabs(x1);
        if (a0 > amax) amax = a0;
        if (a1 > amax) amax = a1;
        amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
        const float d = amax / 127.0f;
        const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
        const auto code = [&](float x) {
            const float v = sycl::round(x * inv);
            if (!sycl::isfinite(v)) return static_cast<int8_t>(sycl::isnan(v) ? 0 : (v > 0.0f ? 127 : -127));
            int qv = static_cast<int>(std::clamp(v, -127.0f, 127.0f));
            return static_cast<int8_t>(qv);
        };
        const int8_t c0 = code(x0), c1 = code(x1);
        const size_t e = size_t(b) * 32 + lane;
        codes[at * D + e] = c0;
        codes[at * D + e + SG] = c1;
        if (lane == 0) scales[at * 4 + b] = static_cast<sycl::half>(d);
        if (mirror) {
            codes[twin * D + e] = c0;
            codes[twin * D + e + SG] = c1;
            if (lane == 0) scales[twin * 4 + b] = static_cast<sycl::half>(d);
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int per_row = h_local + kv_local;
        // Uniform per subgroup, so the collectives below see whole subgroups.
        const int idx = static_cast<int>(it.get_group(0)) * (static_cast<int>(it.get_local_range(0)) / SG) +
                        static_cast<int>(sg.get_group_linear_id());
        if (idx >= t.rows * per_row) return;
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
            const float x = hptr[lane + SG * j];
            val[j] = x;
            s += x * x;
        }
        s = sycl::reduce_over_group(sg, s, sycl::plus<float>());
        const float inv = sycl::rsqrt(s / static_cast<float>(D) + eps);
#pragma unroll
        for (int j = 0; j < PerLane; ++j) {
            const float w = weight ? weight[lane + SG * j] : 1.0f;
            val[j] = val[j] * inv * w;
        }
        if (rope) {
            const int pos = WideSlotTable::pick(t.pos, m);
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
        // The write into the slice, and for a ring its twin.
        const size_t base = t.base_row(m);
        const int r = WideSlotTable::pick(t.kv_pos, m);
        const size_t at = (base + static_cast<size_t>(r)) * kv_local + h;
        const size_t twin = cap ? (base + static_cast<size_t>(r < cap ? r + cap : r - cap)) * kv_local + h : 0;
        const float* vptr = v + (static_cast<size_t>(m) * kv_local + h) * D;
        if constexpr (Q8_KV) {
#pragma unroll
            for (int b = 0; b < D / 32; ++b) {
                quant(sg, lane, b, val[2 * b], val[2 * b + 1], k_q8, k_sc, at, twin, cap != 0);
                quant(sg, lane, b, vptr[b * 32 + lane], vptr[b * 32 + lane + SG], v_q8, v_sc, at, twin, cap != 0);
            }
        } else {
#pragma unroll
            for (int j = 0; j < PerLane; ++j) {
                const int e = lane + SG * j;
                const sycl::half kh = static_cast<sycl::half>(val[j]);
                const sycl::half vh = static_cast<sycl::half>(vptr[e]);
                k_f16[at * D + e] = kh;
                v_f16[at * D + e] = vh;
                if (cap) {
                    k_f16[twin * D + e] = kh;
                    v_f16[twin * D + e] = vh;
                }
            }
        }
    }
};

// Q [rows, h_local, 128], K and V [rows, kv_local, 128]. cap: ring capacity for the twin copy, 0 for none.
template <bool Q8_KV>
inline sycl::event launch_qk_prep_wide(sycl::queue& q, float* qb, float* kb, const float* vb, const float* q_norm, const float* k_norm,
                                       const WideKv& kv, const WideSlotTable& t, int h_local, int kv_local, int head_dim, float eps,
                                       bool rope, float theta, int cap) {
    if (!q.is_in_order()) throw std::invalid_argument("Muse qk_prep_wide needs an in-order queue");
    if (!qb || !kb || !vb || !wide_kv_ok<Q8_KV>(kv)) throw std::invalid_argument("Muse qk_prep_wide: buffer");
    using Kernel = QkPrepWideKernel<Q8_KV>;
    if (head_dim != Kernel::D || t.rows < 1 || t.rows > kMaxWideSlots || h_local < 1 || kv_local < 1 || cap < 0 ||
        size_t(cap) * 2 > t.kv_stride_rows)
        throw std::invalid_argument("Muse qk_prep_wide: unsupported shape");
    for (int m = 0; m < t.rows; ++m)
        if (t.slot[m] < 0 || t.slot[m] >= kMaxWideSlots || t.pos[m] < 0 || t.kv_pos[m] < 0 ||
            uint64_t(t.kv_pos[m]) >= (cap ? uint64_t(cap) * 2 : t.kv_stride_rows))
            throw std::invalid_argument("Muse qk_prep_wide: row outside its slice");
    constexpr int WG = 8 * Kernel::SG;
    const size_t items = static_cast<size_t>(t.rows) * (h_local + kv_local) * Kernel::SG;
    return q.parallel_for(sycl::nd_range<1>((items + WG - 1) / WG * WG, WG),
                          Kernel{qb, kb, vb, q_norm, k_norm, kv.k_f16, kv.v_f16, kv.k_q8, kv.k_sc, kv.v_q8, kv.v_sc, t, h_local,
                                 kv_local, cap, eps, theta, rope});
}

// One work-group per (partition of a row, K/V head); its NSG subgroups are the query heads of that K/V head. Partitions of query
// head h of row m start at row_split_off[m] * n_heads + h * row_splits[m]: with equal rows, the layout of MuseGqa16PartKernel.
template <bool Q8_KV, int NSG = 16>
struct MuseGqa16WidePartKernel {
    static_assert(NSG == 16 || NSG == 8);
    static constexpr int kRows = 2 * kGqa16Tile;           // of one SLM buffer: K of eight keys, then V
    using Vec = sycl::vec<std::conditional_t<Q8_KV, int8_t, sycl::half>, 8>;
    static constexpr size_t kOctets = 2 * kRows * 16;      // two buffers
    static constexpr size_t kScales = Q8_KV ? 2 * kRows * 4 : 1;
    static_assert(kOctets * sizeof(Vec) + kScales * sizeof(sycl::half) <= 32768);

    const float* Q;
    const sycl::half *k_f16, *v_f16;
    const int8_t* k_q8;
    const sycl::half* k_sc;
    const int8_t* v_q8;
    const sycl::half* v_sc;
    float *part_o, *part_ms;
    WideSlotTable table;
    int n_heads, n_kv_heads;
    float scale;
    sycl::local_accessor<Vec, 1> kv_slm;                   // [buffer][row][lane]
    sycl::local_accessor<sycl::half, 1> sc_slm;            // [buffer][row][4]

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<16>,
            sycl::ext::intel::experimental::grf_size<128>};
    }

    // A stripe of a short row, as a subgroup of launch_gqa_attn_kernel<Q8_KV, 16, false> does it: keys k0, k0 + 16, .., and
    // dimensions lane, lane + 16, .. No SLM, so no barrier. At most eight keys, or as many as there are with B70_GQA_SPLITK=0.
    void stripe(const sycl::sub_group& sg, int lane, size_t head, size_t idx, size_t base, int kvh, int64_t k0, int64_t end) const {
        float q_reg[8], acc[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            q_reg[j] = Q[head * 128 + lane + j * 16];
            acc[j] = 0.f;
        }
        float max_s = -1e38f, sum_e = 0.f;
#pragma nounroll
        for (int64_t t = k0; t < end; t += kWideStripes) {
            const size_t kh = (base + size_t(t)) * n_kv_heads + kvh;
            float dot = 0.f;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = lane + j * 16;
                if constexpr (Q8_KV) dot += q_reg[j] * (float(k_sc[kh * 4 + (d >> 5)]) * float(k_q8[kh * 128 + d]));
                else dot += q_reg[j] * float(k_f16[kh * 128 + d]);
            }
            const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
            const float new_max = score > max_s ? score : max_s;
            const float alpha = sum_e > 0.f ? sycl::exp(max_s - new_max) : 0.f;
            const float beta = sycl::exp(score - new_max);
            sum_e = sum_e * alpha + beta;
            max_s = new_max;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int d = lane + j * 16;
                float vv;
                if constexpr (Q8_KV) vv = float(v_sc[kh * 4 + (d >> 5)]) * float(v_q8[kh * 128 + d]);
                else vv = float(v_f16[kh * 128 + d]);
                acc[j] = acc[j] * alpha + beta * vv;
            }
        }
#pragma unroll
        for (int j = 0; j < 8; ++j) part_o[idx * 128 + lane + j * 16] = acc[j];
        if (lane == 0) {
            part_ms[idx * 2] = max_s;
            part_ms[idx * 2 + 1] = sum_e;
        }
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id()), sg_id = int(sg.get_group_linear_id());
        const int wg = int(it.get_group(0));
        const int part = wg / n_kv_heads, kvh = wg % n_kv_heads;
        const int m = table.row_of_split(uint32_t(part));
        const int splits = int(WideSlotTable::pick(table.row_splits, m));
        const int off = int(WideSlotTable::pick(table.row_split_off, m));
        const int sp = part - off, h = kvh * NSG + sg_id;
        const size_t head = size_t(m) * n_heads + h;
        const size_t idx = size_t(off) * n_heads + size_t(h) * splits + sp;
        const size_t base = table.base_row(m);

        const int64_t end = int64_t(WideSlotTable::pick(table.kv_pos, m)) + 1;
        const int64_t start = table.swa_window > 0 && end > table.swa_window ? end - table.swa_window : 0;
        if (table.striped >> m & 1u) {                      // the same for the whole work-group
            stripe(sg, lane, head, idx, base, kvh, start + sp, end);
            return;
        }
        const int64_t row_len = end - start;
        const int64_t block = (row_len + splits - 1) / splits;
        const int k0 = int(start + int64_t(sp) * block);
        const int k1 = int(std::min<int64_t>(end, int64_t(k0) + block));

        // From here on, statement by statement, MuseGqa16PartKernel.
        float q_reg[8], acc[8]{};
#pragma unroll
        for (int e = 0; e < 8; ++e) q_reg[e] = Q[head * 128 + lane * 8 + e];
        constexpr float neg_inf = -std::numeric_limits<float>::infinity();
        float max_s = neg_inf, sum_e = 0.f;

        const auto stage = [&](int t0, int buf) {
#pragma unroll
            for (int row = sg_id; row < kRows; row += NSG) {
                const int t = t0 + (row & (kGqa16Tile - 1));
                if (t >= k1) continue;
                const bool is_v = row >= kGqa16Tile;
                const size_t kh = (base + size_t(t)) * n_kv_heads + kvh;
                const int slot = buf * kRows + row;
                Vec tmp;
                if constexpr (Q8_KV) {
                    const int8_t* src = is_v ? v_q8 : k_q8;
                    const sycl::half* scales = is_v ? v_sc : k_sc;
                    std::memcpy(&tmp, __builtin_assume_aligned(src + kh * 128 + lane * 8, alignof(Vec)), sizeof(Vec));
                    if (lane < 4) sc_slm[slot * 4 + lane] = scales[kh * 4 + lane];
                } else {
                    const sycl::half* src = is_v ? v_f16 : k_f16;
                    std::memcpy(&tmp, __builtin_assume_aligned(src + kh * 128 + lane * 8, alignof(Vec)), sizeof(Vec));
                }
                kv_slm[slot * 16 + lane] = tmp;
            }
        };

        int buf = 1;
#pragma nounroll
        for (int t0 = k0 - kGqa16Tile; t0 < k1; t0 += kGqa16Tile, buf ^= 1) {
            const int next = t0 + kGqa16Tile;
            if (next < k1) stage(next, buf ^ 1);
            const int count = t0 < k0 ? 0 : std::min(kGqa16Tile, k1 - t0);
#pragma nounroll
            for (int i = 0; i < count; ++i) {
                const int k_slot = buf * kRows + i, v_slot = k_slot + kGqa16Tile;
                float dot = 0.f;
                const Vec k = kv_slm[k_slot * 16 + lane];
                const Vec v = kv_slm[v_slot * 16 + lane];
                float vs = 1.f;
                if constexpr (Q8_KV) {
                    const float ks = float(sc_slm[k_slot * 4 + (lane >> 2)]);
                    vs = float(sc_slm[v_slot * 4 + (lane >> 2)]);
#pragma unroll
                    for (int e = 0; e < 8; ++e) dot += q_reg[e] * (ks * float(k[e]));
                } else {
#pragma unroll
                    for (int e = 0; e < 8; ++e) dot += q_reg[e] * float(k[e]);
                }
                const float score = sycl::reduce_over_group(sg, dot, sycl::plus<float>()) * scale;
                const float new_max = std::max(score, max_s);
                const float alpha = sum_e > 0.f ? (max_s == new_max ? 1.f : sycl::exp(max_s - new_max)) : 0.f;
                const float beta = score == neg_inf ? 0.f : (score == new_max ? 1.f : sycl::exp(score - new_max));
                sum_e = sum_e * alpha + beta;
                max_s = new_max;
#pragma unroll
                for (int e = 0; e < 8; ++e) {
                    const float vv = Q8_KV ? vs * float(v[e]) : float(v[e]);
                    acc[e] = beta > 0.f ? acc[e] * alpha + beta * vv : acc[e] * alpha;
                }
            }
            if (next < k1) sycl::group_barrier(it.get_group());
        }
#pragma unroll
        for (int e = 0; e < 8; ++e) part_o[idx * 128 + lane * 8 + e] = acc[e];
        if (lane == 0) {
            part_ms[idx * 2] = k0 >= k1 ? -1e38f : max_s;
            part_ms[idx * 2 + 1] = sum_e;
        }
    }
};

// GqaSplitKMergeKernel<128> takes one split count for all rows; here each row has its own. For a short row it is the last step of
// launch_gqa_attn_kernel, which differs in the start of the maximum and takes exp(0) where the other one writes 1.
struct MuseGqa16WideMergeKernel {
    static constexpr int NSG = detail::kGqaSplitkNsg;
    const float *part_o, *part_ms;
    float* out;
    WideSlotTable table;
    int n_heads;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::oneapi::experimental::sub_group_size<16>,
            sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int wg = int(it.get_group(0)), groups = (n_heads + NSG - 1) / NSG;
        const int m = wg / groups, h = wg % groups * NSG + int(sg.get_group_linear_id());
        if (h >= n_heads) return;
        const int lane = int(sg.get_local_linear_id());
        const int splits = int(WideSlotTable::pick(table.row_splits, m));
        const size_t first = size_t(WideSlotTable::pick(table.row_split_off, m)) * n_heads + size_t(h) * splits;
        const bool striped = table.striped >> m & 1u;
        const float* ms = part_ms + first * 2;
        const float* parts = part_o + first * 128;

        float g_max = striped ? -1e38f : -std::numeric_limits<float>::infinity();
        for (int s = 0; s < splits; ++s)
            if (ms[s * 2 + 1] > 0.f) g_max = std::max(g_max, ms[s * 2]);
        const auto weight = [&](float top) { return !striped && top == g_max ? 1.f : sycl::exp(top - g_max); };
        float g_sum = 0.f, acc[8]{};
#pragma nounroll
        for (int s = 0; s < splits; ++s) {
            if (!(ms[s * 2 + 1] > 0.f)) continue;
            const float w = weight(ms[s * 2]);
            g_sum += ms[s * 2 + 1] * w;
#pragma unroll
            for (int e = 0; e < 8; ++e) acc[e] += parts[size_t(s) * 128 + lane * 8 + e] * w;
        }
        // Finite inputs match launch_gqa_attn_kernel bit-for-bit; non-finite split sums are skipped above.
        const float inv = std::isnan(g_sum) ? g_sum : (g_sum > 0.f ? 1.f / g_sum : 0.f);
        float* op = out + (size_t(m) * n_heads + h) * 128;
#pragma unroll
        for (int e = 0; e < 8; ++e) op[lane * 8 + e] = acc[e] * inv;
    }
};

// Q and out [rows, n_heads, 128]. Two launches for all rows of the table, whatever their lengths. Throws before it submits.
template <bool Q8_KV, int NSG = 16>
inline void launch_muse_gqa16_wide(sycl::queue& q, GqaSplitKWorkspace& splitk_ws, const float* Q, const WideKv& kv, float* out, const WideSlotTable& t,
                                   int n_heads, int n_kv_heads, int head_dim, float scale) {
    if (!q.is_in_order()) throw std::invalid_argument("Muse gqa16_wide needs an in-order queue");
    if (!Q || !out || !wide_kv_ok<Q8_KV>(kv)) throw std::invalid_argument("Muse gqa16_wide: buffer");
    if (head_dim != kWideHeadDim || n_heads < 1 || n_heads > 1024 || n_kv_heads < 1 || n_heads != n_kv_heads * NSG ||
        t.rows < 1 || t.rows > kMaxWideSlots || t.swa_window < 0 || t.scratch_floats(n_heads) > kWideScratchFloats)
        throw std::invalid_argument("Muse gqa16_wide: unsupported shape");
    const size_t max_splits = kWideScratchFloats / (size_t(n_heads) * kWideRowSplitFloats);
    size_t sum = 0;
    for (int m = 0; m < t.rows; ++m) {
        if (t.slot[m] < 0 || t.slot[m] >= kMaxWideSlots || t.kv_pos[m] < 0 ||
            t.kv_pos[m] > std::numeric_limits<int>::max() - kGqa16Tile ||
            uint64_t(t.kv_pos[m]) >= t.kv_stride_rows ||
            t.row_splits[m] < 1 || size_t(t.row_splits[m]) > max_splits ||
            size_t(t.row_splits[m]) > max_splits - sum || size_t(t.row_split_off[m]) != sum)
            throw std::invalid_argument("Muse gqa16_wide: slot table");
        sum += size_t(t.row_splits[m]);
    }
    for (int m = t.rows; m < kMaxWideSlots; ++m)
        if (size_t(t.row_split_off[m]) != sum) throw std::invalid_argument("Muse gqa16_wide: slot table");
    if (sum != size_t(t.total_splits)) throw std::invalid_argument("Muse gqa16_wide: slot table");

    float* const po = splitk_ws.ensure(q, t.scratch_floats(n_heads));
    float* const ms = po + size_t(t.total_splits) * n_heads * 128;
    using Part = MuseGqa16WidePartKernel<Q8_KV, NSG>;
    prof_emit(q.submit([&](sycl::handler& h) {
        sycl::local_accessor<typename Part::Vec, 1> kv_slm(Part::kOctets, h);
        sycl::local_accessor<sycl::half, 1> sc_slm(Part::kScales, h);
        h.parallel_for(sycl::nd_range<1>(size_t(t.total_splits) * n_kv_heads * NSG * 16, NSG * 16),
                       Part{Q, kv.k_f16, kv.v_f16, kv.k_q8, kv.k_sc, kv.v_q8, kv.v_sc, po, ms, t, n_heads, n_kv_heads, scale,
                            kv_slm, sc_slm});
    }));
    constexpr int kMerge = MuseGqa16WideMergeKernel::NSG;
    prof_emit(q.parallel_for(sycl::nd_range<1>(size_t(t.rows) * ((n_heads + kMerge - 1) / kMerge) * kMerge * 16, kMerge * 16),
                             MuseGqa16WideMergeKernel{po, ms, out, t, n_heads}));
}

} // namespace b70::muse
#endif
