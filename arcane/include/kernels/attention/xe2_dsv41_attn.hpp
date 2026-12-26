#pragma once
// DeepSeek-V4.1-Flash-1017. Graph and layout reference: llama.cpp 7d7f0287530b,
// deepseek41.cpp::build_attention41, llama-kv-cache-dsv4.cpp::dsv4_build_comp_plan.
// One sequence, one in-order queue. Compile with -fp-model=precise -ffp-contract=off.
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <new>
#include <stdexcept>

#ifndef B70_SHARED_HOST_ONLY
#include <sycl/sycl.hpp>
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#ifndef B70_XE_LPG
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#endif
#include <type_traits>
#include "../quant/xe2_dsv41_kv_fp4.hpp"
#endif

namespace b70::dsv41_attn {

inline constexpr int kDim = 5120, kQLora = 1280, kHeads = 64, kHeadDim = 512, kRopeDim = 64;
inline constexpr int kOGroups = 8, kOLora = 1024, kIdxHeads = 32, kIdxDim = 128;
inline constexpr int kSwa = 128, kCompRowHalfs = 640;
inline constexpr int kTopK = 512, kCandBlockSize = 8, kCandTopKBlocks = 2048;

struct CommitRange {
    int first_row = 0;
    int num_rows = 0;
};

namespace detail {
inline constexpr int kTile = 2048, kQueries = 256, kWG = 256;
inline constexpr float neg_inf = -std::numeric_limits<float>::infinity();

inline void require(bool valid, const char* message) {
    if (!valid) throw std::invalid_argument(message);
}

inline size_t product(size_t a, size_t b) {
    require(a && b && a <= SIZE_MAX / b, "DSV41 invalid extent");
    return a * b;
}

struct Span {
    uintptr_t begin, end;
    template<class T> Span(const T* p, size_t count) : begin(reinterpret_cast<uintptr_t>(p)), end(begin) {
        if (!count) return; // absent optional argument
        const size_t bytes = product(count, sizeof(T));
        require(p && begin % alignof(T) == 0 && bytes <= UINTPTR_MAX - begin,
                "DSV41 null, misaligned or overflowing buffer");
        end += bytes;
    }
};

inline void check_buffers(std::initializer_list<Span> writes, std::initializer_list<Span> reads = {}) {
    for (const auto& dst : writes) {
        if (dst.begin == dst.end) continue;
        const auto check = [&](const Span& src) {
            require(src.begin == src.end || dst.end <= src.begin || src.end <= dst.begin,
                    "DSV41 overlapping output buffer");
        };
        for (auto p = writes.begin(); p != &dst; ++p) check(*p);
        for (const auto& src : reads) check(src);
    }
}

enum class F32Path { direct, slm, esimd, dpas_balanced, dpas_slm_balanced };

inline F32Path validate_matmul_f32(const float* W, const float* X, float* Y, int M, int N, int K,
                                    const float* bias, bool slm_tiled, bool esimd_exact,
                                    bool dpas_balanced = false, bool dpas_slm = true) {
    require(M > 0 && N > 0 && K > 0, "DSV41 invalid matmul");
    check_buffers({{Y, product(M, N)}}, {{W, product(N, K)}, {X, product(M, K)},
                                        {bias, bias ? size_t(N) : 0}});
#ifndef B70_XE_LPG
    if (dpas_balanced && M >= 16 && K % 32 == 0 && N >= 16 &&
        (N >= 1024 || M >= 64 || (M >= 33 && N >= 384)))
        return dpas_slm && M >= 32 && N >= 64 ? F32Path::dpas_slm_balanced : F32Path::dpas_balanced;
#else
    (void)dpas_balanced;
    (void)dpas_slm;
#endif
    if (K % 64) return F32Path::direct;
    if (esimd_exact) return F32Path::esimd;
    return slm_tiled && M >= 5 ? F32Path::slm : F32Path::direct;
}

inline int end_pos(int pos0, int M) {
    require(pos0 >= 0 && M > 0 && pos0 <= INT32_MAX - M, "DSV41 invalid token range");
    return pos0 + M;
}

inline bool valid_eps(float eps) { return eps > 0 && std::isfinite(eps); }
inline int ceil_div(int n, int d) { return n / d + (n % d != 0); }

inline CommitRange completed(int pos0, int M, int ratio) {
    require(ratio == 1 || ratio == 2, "DSV41 invalid compression ratio");
    return {pos0 / ratio, end_pos(pos0, M) / ratio - pos0 / ratio};
}

// Resolve once on the host. Even a one-ULP error in theta_step matters at 1M.
// ggml.c::ggml_rope_yarn_corr_dims (truncate), models.h::dsv4_rope_attn_factor.
struct Rope {
    float theta_step, low, high, magnitude;
    bool yarn;

    float angle(int pos, int pair) const {
        float theta = float(pos);
        for (int j = 0; j < pair; ++j) theta *= theta_step;
        if (!yarn) return theta;
        const float y = (float(pair) - low) / (high - low);
        const float ramp = 1.0f - (y < 0 ? 0.0f : y > 1 ? 1.0f : y);
        return (theta * (1.0f / 16)) * (1.0f - ramp) + theta * ramp;
    }
};

inline Rope resolve_rope(int ratio) {
    require(ratio >= 0 && ratio <= 2, "DSV41 invalid RoPE ratio");
    const float base = ratio ? 160000.0f : 10000.0f;
    const float step = std::pow(base, -2.0f / kRopeDim);
    if (!ratio) return {step, 0, 0, 1, false};
    const auto corr = [=](float beta) {
        return kRopeDim * std::log(65536.0f / (beta * 2 * 3.14159265358979323846f))
               / (2 * std::log(base));
    };
    const float scale = 1.0f + 0.1f * std::log(16.0f);
    return {step, std::max(0.0f, std::floor(corr(32))), std::min(63.0f, std::ceil(corr(1))),
            (1.0f / scale) * scale, true};
}

inline void rotate(float* v, float c, float s) {
    const float x = v[0], y = v[1];
    v[0] = x * c - y * s;
    v[1] = x * s + y * c;
}

inline float pool_pair(float a, float b, float ga, float gb) {
    const float mx = ga > gb ? ga : gb;
    const float u = std::exp(ga - mx), v = std::exp(gb - mx);
    const float inv = 1.0f / (u + v);
    return a * (u * inv) + b * (v * inv);
}

// Numeric FP32 ordering with smaller row ID winning ties, including signed zero.
// Zero key is reserved for an absent candidate, strictly below even masked -inf.
inline uint64_t key(float score, int id) {
    const uint32_t bits = std::bit_cast<uint32_t>(score == 0.0f ? 0.0f : score);
    const uint32_t rank = bits & 0x80000000u ? ~bits : bits ^ 0x80000000u;
    return (uint64_t(rank) << 32) | ~uint32_t(id);
}

inline float key_score(uint64_t k) {
    const uint32_t rank = k >> 32;
    return std::bit_cast<float>(rank & 0x80000000u ? rank ^ 0x80000000u : ~rank);
}

inline int key_id(uint64_t k, int missing) { return k ? int(~uint32_t(k)) : missing; }

inline int sort_size(int n) {
    int size = 1;
    while (size < n) size *= 2;
    return size;
}

// Each comparison owns both operands. The serial host test executes the same
// network against an independent STL ranking. Device storage is entirely SLM.
template<class Keys, class Barrier>
inline void sort_desc(Keys keys, int n, int lane, int stride, Barrier barrier) {
    for (int size = 2; size <= n; size *= 2) {
        for (int half = size / 2; half; half /= 2) {
            for (int t = lane; t < n / 2; t += stride) {
                const int i = t + (t & -half);
                const uint64_t a = keys[i], b = keys[i + half];
                if ((i & size) ? a > b : a < b) {
                    keys[i] = b;
                    keys[i + half] = a;
                }
            }
            barrier();
        }
    }
}

// Scratch for a query: tile (scores and IDs), retained rows, then retained
// block maxima or the deduplicated input block IDs. A tile ends on a block
// boundary except at the end of the context. No per-context score matrix.
struct Layout {
    int top, blocks;
    int block_offset() const { return kTile + top; }
    int stride() const { return block_offset() + blocks; }
};

inline Layout layout(int top, int blocks) {
    require(top > 0 && top <= kTopK && blocks > 0 && blocks <= kCandTopKBlocks,
            "DSV41 invalid Lightning top-k sizes");
    return {top, blocks};
}

// Preserve the fixed list length, marking duplicates and out-of-range blocks
// with holes. This handles repeated IDs even if they were in different tiles.
template<class Keys, class Barrier>
inline void unique_blocks(const int32_t* src, int32_t* dst, int count, int blocks, Keys ids,
                          int lane, int stride, Barrier barrier) {
    const int cap = sort_size(count);
    for (int i = lane; i < cap; i += stride) {
        const int id = i < count ? src[i] : -1;
        ids[i] = id >= 0 && id < blocks ? ~uint32_t(id) : 0u;
    }
    barrier();
    sort_desc(ids, cap, lane, stride, barrier);
    for (int i = lane; i < count; i += stride)
        dst[i] = ids[i] && (!i || ids[i] != ids[i - 1]) ? int(~ids[i]) : -1;
}

// Merge width of a launch with few work-groups. The sorting network's result does not depend on how many lanes share
// it, only its time does: 256 lanes leave the cores idle when only a few groups run. Card 4, 4096 keys: 89 / 56 / 43 us
// for 256 / 512 / 1024 lanes; 2048 keys 49 / 35 / 30; 1024 keys 31 / 25 / 26.
inline constexpr size_t topk_merge_lanes(int keys, size_t max_wg = 1024) {
    size_t want = keys >= 2048 ? 1024 : 512;
    while (want > 256 && want > max_wg) want /= 2;
    return want;
}
// Wave-28Y: up to this many merge groups per launch widen; more of them already fill the card with 256 lanes each.
inline constexpr size_t kTopkMergeWideGroups = 64;

// A restricted list may contain invalid IDs, duplicates or a partial last
// block. Keep genuine masked rows and use n_comp for any missing slots so
// that a visible row outside the candidate set can never leak into attention.
inline int candidate_row(const int32_t* blocks, int i, int bs, int n_comp) {
    if (!blocks) return i;
    const int block = blocks[i / bs];
    if (block < 0 || block > (n_comp - 1) / bs) return n_comp;
    const size_t row = size_t(block) * bs + i % bs;
    return row < size_t(n_comp) ? int(row) : n_comp;
}

struct Merge {
    int offset, count, keep, limit, base, bs, visible;
    bool pooled;
    int tile_rows;

    uint64_t read(int i, const float* scores, const int32_t* ids) const {
        if (i >= count) {
            if (!base || i >= count + keep) return 0;
            const int slot = offset + (i - count);
            return ids[slot] < limit ? key(scores[slot], ids[slot]) : 0;
        }
        if (!pooled) return ids[i] < limit ? key(scores[i], ids[i]) : 0;
        float best = neg_inf;
        for (int t = i * bs; t < (i + 1) * bs && t < tile_rows; ++t)
            if (scores[t] > best) best = scores[t];
        const int block = base / bs + i;
        if (visible && block == (visible - 1) / bs) best += 1e30f;
        return key(best, block);
    }

    template<class Keys, class Barrier>
    void run(float* scores, int32_t* ids, int32_t* out, Keys keys, int lane, int stride,
             Barrier barrier) const {
        const int n = sort_size(count + keep);
        for (int i = lane; i < n; i += stride) keys[i] = read(i, scores, ids);
        barrier(true); // Retire global reads of the previous carry before reusing it.
        sort_desc(keys, n, lane, stride, barrier);
        if (!out) {
            for (int i = lane; i < keep; i += stride) {
                const uint64_t k = keys[i];
                ids[offset + i] = key_id(k, limit);
                scores[offset + i] = k ? key_score(k) : neg_inf;
            }
            return;
        }
        if (!pooled) {
            // Convert just the winning prefix to descending complements.
            const int p = sort_size(keep);
            for (int i = lane; i < p; i += stride)
                keys[i] = i < keep ? ~uint32_t(key_id(keys[i], limit)) : 0u;
            barrier();
            sort_desc(keys, p, lane, stride, barrier);
        }
        for (int i = lane; i < keep; i += stride) out[i] = key_id(keys[i], limit);
    }
};

} // namespace detail

// Element count for EACH buffer (float scores and int32_t IDs). Reuse across
// query batches of 256. Defaults need at most 4.5 MiB each at any context.
inline constexpr size_t select_scratch_floats_needed(int M) {
    return M <= 0 ? 0 : size_t(std::min(M, detail::kQueries)) *
                          (detail::kTile + kTopK + kCandTopKBlocks);
}

inline size_t select_scratch_floats(int max_M, int max_ctx, int ratio, int top_k_rows = kTopK,
                                    int cand_topk_blocks = kCandTopKBlocks) {
    detail::require(max_M > 0 && max_ctx > 0 && (ratio == 1 || ratio == 2),
                    "DSV41 invalid Lightning extent");
    const auto plan = detail::layout(top_k_rows, cand_topk_blocks);
    return max_ctx < ratio ? 0 : size_t(std::min(max_M, detail::kQueries)) * plan.stride();
}

#ifndef B70_SHARED_HOST_ONLY
// Wave-31 (--kv fp4): the compressed rows of one source as a reader sees them. Either FP16 rows [n, 640], or an exact-890
// FP4 slab of `rows` rows (dsv41_kv_fp4::Fp4SlabLayout). Every FP4 reader computes what the FP16 kernel computes on
// sycl::half(dequantized value). An FP4 source never sets f16, so a path that only knows FP16 rows fails its null check.
struct CompRows {
    const sycl::half* f16 = nullptr;
    const uint8_t* fp4 = nullptr;
    int rows = 0;   // of the slab: they fix the offsets of its planes
    CompRows() = default;
    CompRows(const sycl::half* p) : f16(p) {}
    CompRows(const uint8_t* slab, int slab_rows) : fp4(slab), rows(slab_rows) {}
    bool is_fp4() const { return fp4 != nullptr; }
    explicit operator bool() const { return f16 || fp4; }
    dsv41_kv_fp4::Fp4SlabLayout layout() const { return dsv41_kv_fp4::Fp4SlabLayout(size_t(rows)); }
};
struct CompRowsOut {
    sycl::half* f16 = nullptr;
    uint8_t* fp4 = nullptr;
    int rows = 0;
    CompRowsOut() = default;
    CompRowsOut(sycl::half* p) : f16(p) {}
    CompRowsOut(uint8_t* slab, int slab_rows) : fp4(slab), rows(slab_rows) {}
    operator CompRows() const { return fp4 ? CompRows(fp4, rows) : CompRows(f16); }
};

namespace detail {
// Kernel arguments. Latent planes: 256 and 32 bytes per row. Index planes: 64 bytes and one word per row.
struct Fp4Comp { const uint8_t *data = nullptr, *scale = nullptr; };
struct Fp4Idx { const uint8_t* data = nullptr; const uint32_t* scale = nullptr; };
template<bool FP4> using CompSrc = std::conditional_t<FP4, Fp4Comp, const sycl::half*>;
template<bool FP4> using IdxSrc = std::conditional_t<FP4, Fp4Idx, const sycl::half*>;   // FP16: the base of the 640-wide rows

template<bool FP4>
inline CompSrc<FP4> comp_src(const CompRows& c) {
    if constexpr (!FP4) return c.f16;
    else if (!c.fp4) return {};
    else return {c.fp4, c.fp4 + c.layout().comp_scale_offset};
}
template<bool FP4>
inline IdxSrc<FP4> idx_src(const CompRows& c) {
    if constexpr (!FP4) return c.f16;
    else if (!c.fp4) return {};
    else return {c.fp4 + c.layout().idx_data_offset, dsv41_kv_fp4::idx_scales(c.fp4, c.layout(), 0)};
}

// The first n rows of a source (FP4: the whole slab, whose planes are not contiguous per row).
inline Span comp_span(const CompRows& c, size_t n) {
    if (!c.fp4) return {c.f16, n * kCompRowHalfs};
    require(c.rows > 0 && n <= size_t(c.rows) && reinterpret_cast<uintptr_t>(c.fp4) % 64 == 0,
            "DSV41 FP4 rows need a 64-byte aligned slab that holds them");
    return {c.fp4, n ? c.layout().total_bytes : 0};
}

// SIMT readers: element d of one row, as the FP16 value the DPAS kernels use.
struct Fp4IdxRow {
    const uint8_t* data;
    uint32_t scales;
    sycl::half operator[](int d) const {
        const uint32_t code = (uint32_t(data[d >> 1]) >> ((d & 1) * 4)) & 15u;
        return sycl::half(dsv41_kv_fp4::idx_code_value(code, scales >> ((d >> 5) * 8)));
    }
};
inline const sycl::half* idx_row(const sycl::half* comp, size_t row) { return comp + row * kCompRowHalfs + kHeadDim; }
inline Fp4IdxRow idx_row(const Fp4Idx& k, size_t row) {
    return {k.data + row * dsv41_kv_fp4::kIdxDataBytes, k.scale[row]};
}
// A row of the raw window (always FP16) or of an FP4 source.
struct WindowOrFp4Row {
    const sycl::half* raw = nullptr;
    const uint8_t *data = nullptr, *scale = nullptr;
    WindowOrFp4Row(const sycl::half* p) : raw(p) {}
    WindowOrFp4Row(const uint8_t* d, const uint8_t* s) : data(d), scale(s) {}
    explicit operator bool() const { return raw || data; }
    float operator[](int d) const {
        if (raw) return float(raw[d]);
        return dsv41_kv_fp4::comp_code_value((uint32_t(data[d >> 1]) >> ((d & 1) * 4)) & 15u, scale[d >> 4]);
    }
};
template<bool FP4> using ValueRow = std::conditional_t<FP4, WindowOrFp4Row, const sycl::half*>;
inline const sycl::half* comp_row(const sycl::half* comp, size_t row) { return comp + row * kCompRowHalfs; }
inline WindowOrFp4Row comp_row(const Fp4Comp& c, size_t row) {
    return {c.data + row * dsv41_kv_fp4::kCompDataBytes, c.scale + row * dsv41_kv_fp4::kCompScaleBytes};
}

// Word w of a row's 356 bytes, in plane order: 64 words of latent codes, 8 of their scales, 16 of index codes, 1 of theirs.
inline constexpr size_t kFp4RowWords = dsv41_kv_fp4::kFp4RowBytes / 4;
static_assert(kFp4RowWords == 89);
inline uint32_t* fp4_word(uint8_t* slab, const dsv41_kv_fp4::Fp4SlabLayout& l, size_t row, size_t w) {
    size_t off;
    if (w < 64) off = l.comp_data_offset + row * 256 + w * 4;
    else if (w < 72) off = l.comp_scale_offset + row * 32 + (w - 64) * 4;
    else if (w < 88) off = l.idx_data_offset + row * 64 + (w - 72) * 4;
    else off = l.idx_scale_offset + row * 4;
    return reinterpret_cast<uint32_t*>(slab + off);
}
inline const uint32_t* fp4_word(const uint8_t* slab, const dsv41_kv_fp4::Fp4SlabLayout& l, size_t row, size_t w) {
    return fp4_word(const_cast<uint8_t*>(slab), l, row, w);
}

template<class Body>
struct Kernel {
    Body body;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const { body(it); }
};

inline void ordered(sycl::queue& q) {
    require(q.is_in_order(), "DSV41 requires an in-order queue");
}

template<class Body>
inline void elements(sycl::queue& q, size_t n, Body body) {
    ordered(q);
    require(n && n <= SIZE_MAX - (kWG - 1), "DSV41 invalid launch extent");
    q.parallel_for(sycl::nd_range<1>{((n - 1) / kWG + 1) * kWG, kWG},
                   Kernel{[=](sycl::nd_item<1> it) {
        const size_t i = it.get_global_linear_id();
        if (i < n) body(i);
    }});
}

inline float sum16(sycl::sub_group sg, float v) {
    v += sycl::permute_group_by_xor(sg, v, 8);
    v += sycl::permute_group_by_xor(sg, v, 4);
    v += sycl::permute_group_by_xor(sg, v, 2);
    v += sycl::permute_group_by_xor(sg, v, 1);
    return v;
}

using LocalFloats = sycl::local_accessor<float, 1>;
inline float sum256(sycl::nd_item<1> it, LocalFloats partial, float x) {
    const auto sg = it.get_sub_group();
    const int lane = sg.get_local_linear_id();
    const float v = sum16(sg, x);
    if (lane == 0) partial[sg.get_group_linear_id()] = v;
    it.barrier(sycl::access::fence_space::local_space);
    return sum16(sg, partial[lane]);
}

template<int MT>
struct MatmulF32SlmExactKernel {
    const float* W_nk;
    const float* X_mk;
    float* Y_mn;
    const float* bias_n;
    int M, N, K;
    size_t n_groups;
    LocalFloats x_slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int wg_id = int(it.get_group(0));
        const int lid = int(it.get_local_linear_id());
        const int sg_id = int(sg.get_group_linear_id());
        const int lane = int(sg.get_local_linear_id());
        const int m0 = (wg_id / int(n_groups)) * MT;
        const size_t n = size_t(wg_id % int(n_groups)) * 8u + size_t(sg_id);
        const int r_cnt = sycl::min(MT, M - m0);
        const bool active_n = n < size_t(N);
        const float* w = active_n ? (W_nk + n * size_t(K)) : nullptr;

        float d[MT];
#pragma unroll
        for (int m = 0; m < MT; ++m) d[m] = 0.0f;

        for (size_t k0 = 0; k0 < size_t(K); k0 += 64u) {
            if (k0 > 0u) it.barrier(sycl::access::fence_space::local_space);
            for (int i = lid; i < MT * 64; i += 128) {
                const int rm = i >> 6;
                const int rk = i & 63;
                x_slm[i] = (rm < r_cnt) ? X_mk[size_t(m0 + rm) * size_t(K) + k0 + size_t(rk)] : 0.0f;
            }
            it.barrier(sycl::access::fence_space::local_space);
            if (active_n) {
                const float w0 = w[k0 + size_t(lane)];
                const float w1 = w[k0 + 16u + size_t(lane)];
                const float w2 = w[k0 + 32u + size_t(lane)];
                const float w3 = w[k0 + 48u + size_t(lane)];
#pragma unroll
                for (int m = 0; m < MT; ++m) {
                    d[m] += x_slm[m * 64 + lane] * w0;
                    d[m] += x_slm[m * 64 + 16 + lane] * w1;
                    d[m] += x_slm[m * 64 + 32 + lane] * w2;
                    d[m] += x_slm[m * 64 + 48 + lane] * w3;
                }
            }
        }
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < r_cnt) {
                const float red = sum16(sg, d[m]);
                if (lane == 0 && active_n) {
                    const float b = bias_n ? bias_n[n] : 0.0f;
                    Y_mn[size_t(m0 + m) * size_t(N) + n] = bias_n ? red + b : red;
                }
            }
        }
    }
};

template<int MT>
inline void launch_matmul_f32_slm(sycl::queue& q, const float* W_nk, const float* X_mk, float* Y_mn,
                                  int M, int N, int K, const float* bias_n) {
    constexpr size_t local_size = 128;
    const size_t n_groups = (size_t(N) + 7u) / 8u;
    const size_t row_groups = (size_t(M) + size_t(MT - 1)) / size_t(MT);
    const size_t total_wgs = product(row_groups, n_groups);
    const size_t global_threads = product(total_wgs, local_size);
    q.submit([&](sycl::handler& h) {
        LocalFloats x_slm(size_t(MT) * 64u, h);
        h.parallel_for(sycl::nd_range<1>{global_threads, local_size},
                       MatmulF32SlmExactKernel<MT>{W_nk, X_mk, Y_mn, bias_n, M, N, K, n_groups, x_slm});
    });
}

namespace es = sycl::ext::intel::esimd;

// Lane zero of sum16 above. Preserve both the pairing and operand order.
ESIMD_INLINE float esimd_sum16(es::simd<float, 16> v) {
    es::simd<float, 8> s8 = v.select<8, 1>(0) + v.select<8, 1>(8);
    es::simd<float, 4> s4 = s8.select<4, 1>(0) + s8.select<4, 1>(4);
    es::simd<float, 2> s2 = s4.select<2, 1>(0) + s4.select<2, 1>(2);
    return float(s2[0]) + float(s2[1]);
}

// VC emits mad even with -ffp-contract=off. As in tp_p2p_ink.hpp's
// burst::rounded, an opaque zero kernel argument keeps the product rounded
// separately without changing any of its bits.
ESIMD_INLINE es::simd<float, 16> rounded_product(es::simd<float, 16> x, es::simd<float, 16> w,
                                                 uint32_t zero) {
    es::simd<float, 16> p = x * w;
    es::simd<uint32_t, 16> bits = p.bit_cast_view<uint32_t>().read() ^ zero;
    return bits.bit_cast_view<float>();
}

// Prefill uses GM x TM threads. Each stages one 64-float X row, then
// computes a TM x TN register tile. GM=0 gives independent decode threads.
template<int TM, int TN, int GM>
struct MatmulF32EsimdExactKernel {
    static constexpr int rows = GM ? GM * TM : TM;
    static constexpr int cols = GM ? TM * TN : TN;
    static constexpr int threads = GM ? rows : 1;
    const float *W, *X;
    float* Y;
    const float* bias;
    size_t M, N, K;
    uint32_t zero;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr auto cached = es::properties{es::alignment<4>, es::cache_hint_L1<es::cache_hint::cached>,
                                               es::cache_hint_L2<es::cache_hint::cached>};
        constexpr unsigned row_bytes = 64 * sizeof(float);
        if constexpr (GM) es::slm_init<2 * rows * row_bytes>();
        const unsigned tid = it.get_local_linear_id();
        const size_t base = it.get_group(0) * rows;
        const unsigned rm = (tid / TM) * TM;
        const size_t m = base + rm, n = it.get_group(1) * cols + (tid % TM) * TN;
        es::simd<float, 16> acc[TM][TN];
#pragma unroll
        for (int i = 0; i < TM; ++i) {
#pragma unroll
            for (int j = 0; j < TN; ++j) acc[i][j] = 0.0f;
        }

        // Give short batches several independent loads in flight. No K
        // splitting: each lane has one chain all the way through the dot.
        constexpr int unroll_k = GM ? 1 : 4;
#pragma unroll(unroll_k)
        for (size_t k = 0; k < K; k += 64) {
            es::simd<float, 64> w[TN], x[TM];
#pragma unroll
            for (int j = 0; j < TN; ++j) {
                // Redirect inactive tail loads to a valid row. Only live
                // outputs are stored, and all threads reach every barrier.
                const size_t col = n + j < N ? n + j : 0;
                w[j] = es::block_load<float, 64>(W + col * K + k, cached);
            }
            if constexpr (GM) {
                // Alternate banks: the next barrier retires all reads of
                // this bank before it can be reused two iterations later.
                const unsigned bank = (k & 64) ? rows * row_bytes : 0;
                const size_t row = base + tid < M ? base + tid : 0;
                es::slm_block_store<float, 64>(bank + tid * row_bytes,
                    es::block_load<float, 64>(X + row * K + k, cached));
                es::barrier();
#pragma unroll
                for (int i = 0; i < TM; ++i)
                    x[i] = es::slm_block_load<float, 64>(bank + (rm + i) * row_bytes);
            } else {
#pragma unroll
                for (int i = 0; i < TM; ++i)
                    x[i] = es::block_load<float, 64>(X + (m + i < M ? m + i : m) * K + k, cached);
            }
#pragma unroll
            for (int s = 0; s < 64; s += 16) {
#pragma unroll
                for (int i = 0; i < TM; ++i) {
#pragma unroll
                    for (int j = 0; j < TN; ++j)
                        acc[i][j] += rounded_product(x[i].template select<16, 1>(s),
                                                     w[j].template select<16, 1>(s), zero);
                }
            }
        }
#pragma unroll
        for (int j = 0; j < TN; ++j) {
            if (n + j >= N) continue;
            const float b = bias ? bias[n + j] : 0.0f;
#pragma unroll
            for (int i = 0; i < TM; ++i) {
                if (m + i >= M) continue;
                const float v = esimd_sum16(acc[i][j]);
                Y[(m + i) * N + n + j] = bias ? v + b : v;
            }
        }
    }
};

template<int TM, int TN, int GM>
inline void launch_matmul_f32_esimd(sycl::queue& q, const float* W, const float* X, float* Y,
                                    size_t M, size_t N, size_t K, const float* bias) {
    using Tile = MatmulF32EsimdExactKernel<TM, TN, GM>;
    const size_t mg = (M + Tile::rows - 1) / Tile::rows;
    const size_t ng = (N + Tile::cols - 1) / Tile::cols;
    q.parallel_for(sycl::nd_range<2>{{mg, ng * Tile::threads}, {1, Tile::threads}},
                   Tile{W, X, Y, bias, M, N, K, 0u});
}

#ifndef B70_XE_LPG
namespace xmx = sycl::ext::intel::esimd::xmx;

ESIMD_INLINE void store_dpas_tile(float* Y, const float* bias, size_t M, size_t N, size_t m, size_t n,
                                  es::simd<float, 128> main_sum, es::simd<float, 128> correction) {
    if (m >= M || n >= N) return;
    const es::simd<uint32_t, 16> lane(0, 1);
    const es::simd_mask<16> live = lane < uint32_t(N - n);
    const es::simd<uint32_t, 16> bytes = lane * 4u;
    es::simd<float, 16> b = 0.0f;
    if (bias) b = es::gather<float, 16>(bias + n, bytes, live, b);
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        if (m + i >= M) continue;
        const es::simd<float, 16> v = main_sum.select<16, 1>(i * 16) + correction.select<16, 1>(i * 16);
        es::scatter<float, 16>(Y + (m + i) * N + n, bytes, v + b, live);
    }
}

// Opt-in approximate prefill. Each thread owns an 8x16 output tile and
// splits both operands in registers. No prepacked weights, scratch or SLM.
struct MatmulF32DpasBalancedKernel {
    using bf = sycl::ext::oneapi::bfloat16;
    const float *W, *X;
    float* Y;
    const float* bias;
    size_t M, N, K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr auto cached = es::properties{es::alignment<4>, es::cache_hint_L1<es::cache_hint::cached>,
                                               es::cache_hint_L2<es::cache_hint::cached>};
        const size_t m = it.get_global_id(0) * 8, n = it.get_global_id(1) * 16;
        if (m >= M) return;
        const es::simd<uint32_t, 16> lane(0, 1);
        const es::simd_mask<16> live = lane < uint32_t(N - n);
        const es::simd<uint64_t, 16> offsets(0, K * sizeof(float));
        es::simd<float, 128> main_sum = 0.0f, correction = 0.0f;
#pragma unroll 1
        for (size_t k = 0; k < K; k += 16) {
            // Each gather returns eight K planes of 16 columns. Interleave
            // adjacent planes into VNNI pairs at dword (k/2)*16 + column.
            es::simd<bf, 256> wh, wl;
#pragma unroll
            for (int t = 0; t < 2; ++t) {
                const auto w = es::gather<float, 128, 8>(W + n * K + k + t * 8, offsets, live,
                                                         es::simd<float, 128>(0.0f), cached);
                es::simd<bf, 128> hi(w), lo(w - es::simd<float, 128>(hi));
#pragma unroll
                for (int d = 0; d < 8; ++d) {
                    const int p = t * 128 + (d / 2) * 32 + d % 2;
                    wh.select<16, 2>(p) = hi.select<16, 1>(d * 16);
                    wl.select<16, 2>(p) = lo.select<16, 1>(d * 16);
                }
            }
            es::simd<float, 128> x;
#pragma unroll
            for (int i = 0; i < 8; ++i) {
                const size_t row = m + i < M ? m + i : m;
                x.select<16, 1>(i * 16) = es::block_load<float, 16>(X + row * K + k, cached);
            }
            const es::simd<bf, 128> xh(x), xl(x - es::simd<float, 128>(xh));
            // Accumulate the small cross terms separately to avoid rounding
            // each one into the much larger running high product.
            main_sum = xmx::dpas<8, 8, float>(main_sum, wh, xh);
            correction = xmx::dpas<8, 8, float>(correction, wh, xl);
            correction = xmx::dpas<8, 8, float>(correction, wl, xh);
        }
        store_dpas_tile(Y, bias, M, N, m, n, main_sum, correction);
    }
};

// Wave-21C. A 4x4 group shares both operands across four consumers each.
// Each 12 KiB bank holds hi and lo planes of X[2][32][16] and VNNI
// W[4][2][8][16] (dwords). Alternating banks makes a single barrier per
// K=32 sufficient: it also retires reads of the other bank before reuse.
struct MatmulF32DpasSlmBalancedKernel {
    using bf = sycl::ext::oneapi::bfloat16;
    static constexpr unsigned rows = 32, cols = 64;
    static constexpr unsigned x_bytes = rows * 32 * sizeof(bf);
    static constexpr unsigned plane = x_bytes + cols * 32 * sizeof(bf);
    const float *W, *X;
    float* Y;
    const float* bias;
    size_t M, N, K;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        constexpr auto cached = es::properties{es::alignment<4>, es::cache_hint_L1<es::cache_hint::cached>,
                                               es::cache_hint_L2<es::cache_hint::cached>};
        es::slm_init<4 * plane>();
        const unsigned tm = it.get_local_id(0), tn = it.get_local_id(1), tid = tm * 4 + tn;
        const size_t m0 = it.get_group(0) * rows, n0 = it.get_group(1) * cols;
        // Each producer owns four adjacent W rows. Lane p writes the four
        // packed BF16 pairs at columns 4*tn..4*tn+3 of pair row p.
        const es::simd<uint32_t, 16> w_offsets(x_bytes + tm * 1024 + tn * 16, 64);
        es::simd<float, 128> main_sum = 0.0f, correction = 0.0f;
#pragma unroll 1
        for (size_t k = 0; k < K; k += 32) {
            const unsigned bank = (k & 32) ? 2 * plane : 0;
            es::simd<float, 128> w;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const size_t col = n0 + tid * 4 + j;
                w.select<32, 1>(j * 32) = es::block_load<float, 32>(W + (col < N ? col : 0) * K + k, cached);
            }
            es::simd<bf, 128> wh(w), wl(w - es::simd<float, 128>(wh));
            es::slm_scatter<uint32_t, 64, 4>(w_offsets + bank, wh.bit_cast_view<uint32_t>());
            es::slm_scatter<uint32_t, 64, 4>(w_offsets + bank + plane, wl.bit_cast_view<uint32_t>());

#pragma unroll
            for (int i = 0; i < 2; ++i) {
                const unsigned r = tid * 2 + i;
                const size_t row = m0 + r;
                const auto x = es::block_load<float, 32>(X + (row < M ? row : 0) * K + k, cached);
                es::simd<bf, 32> xh(x), xl(x - es::simd<float, 32>(xh));
#pragma unroll
                for (int s = 0; s < 2; ++s) {
                    const unsigned dst = bank + (s * rows + r) * 32;
                    es::slm_block_store<bf, 16>(dst, xh.select<16, 1>(s * 16));
                    es::slm_block_store<bf, 16>(dst + plane, xl.select<16, 1>(s * 16));
                }
            }
            es::barrier();
            // Keep V1's K order and separate cross-term accumulator.
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const unsigned a = bank + (s * rows + tm * 8) * 32;
                const unsigned b = bank + x_bytes + (tn * 2 + s) * 512;
                const auto ah = es::slm_block_load<bf, 128>(a);
                const auto bh = es::slm_block_load<bf, 256>(b);
                main_sum = xmx::dpas<8, 8, float>(main_sum, bh, ah);
                const auto al = es::slm_block_load<bf, 128>(a + plane);
                correction = xmx::dpas<8, 8, float>(correction, bh, al);
                const auto bl = es::slm_block_load<bf, 256>(b + plane);
                correction = xmx::dpas<8, 8, float>(correction, bl, ah);
            }
        }
        store_dpas_tile(Y, bias, M, N, m0 + tm * 8, n0 + tn * 16, main_sum, correction);
    }
};

// Wave-20Y opt-in Lightning scorer (lossy: different reduction order). One
// 16-thread WG per (query, key span); each thread scores 8 keys per step.
// Per head the query is scaled by 2^e (max |q| -> [2^14, 2^15)) and split into
// FP16 hi + lo halves; keys are already FP16, so DPAS products are exact and
// only the FP32 accumulation order differs. iw absorbs 2^-e exactly.
// FP4 (Wave-31): the keys come from the index planes of a slab, as FP16 in registers.
template<bool Split, bool FP4 = false>
struct TopkDpasScorer {
    static constexpr int kThreads = 16, kRows = 8, kParts = Split ? 2 : 1;
    static constexpr uint32_t kTileBytes = 512, kQBytes = kTileBytes * 8 * 2 * kParts;
    static constexpr uint32_t kSlm = kQBytes + kIdxHeads * sizeof(float);
    static_assert(kIdxHeads == 2 * kThreads && kIdxDim == 128 && kCompRowHalfs % 128 == 0);

    IdxSrc<FP4> comp;
    const float *iq, *iw;
    float* scores;
    int32_t* ids;
    int pos0, first, ratio, n_comp, base, count, bs, stride, block_offset, wgs, iters;
    bool restricted;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using hf = sycl::half;
        constexpr auto a16 = es::properties{es::alignment<16>};
        es::slm_init<kSlm>();
        const int g = it.get_group(0), tid = it.get_local_id(0);
        const int t = g / wgs, w = g % wgs, m = first + t, off = t * stride;
        // VNNI B tile (16 dims x 16 heads): dword p * 16 + n holds dims 2p, 2p + 1 of head n.
        es::simd<uint32_t, 64> voff;
#pragma unroll
        for (int j = 0; j < 64; ++j) voff[j] = (j / 8) * kTileBytes + (j % 8) * 64;
#pragma unroll
        for (int hh = 0; hh < 2; ++hh) {
            const int h = tid * 2 + hh, ht = h / 16, n = h % 16;
            const es::simd<float, 128> qf =
                es::block_load<float, 128>(iq + (size_t(m) * kIdxHeads + h) * kIdxDim, a16);
            const float mx = es::hmax<float>(es::abs<float>(qf));
            const uint32_t bits = std::bit_cast<uint32_t>(mx);
            int e = 0;
            if (mx > 0.0f && (bits >> 23) < 255u)
                e = std::min(126, std::max(-114, 15 - (int((bits >> 23) & 0xffu) - 126)));
            const float scale = std::bit_cast<float>(uint32_t(e + 127) << 23);
            const float inv = std::bit_cast<float>(uint32_t(127 - e) << 23);
            const es::simd<float, 128> qs = qf * scale;
            es::simd<hf, 128> part[2];
            part[0] = es::simd<hf, 128>(qs);
            if constexpr (Split) part[1] = es::simd<hf, 128>(qs - es::simd<float, 128>(part[0]));
#pragma unroll
            for (int p = 0; p < kParts; ++p) {
                es::simd<uint32_t, 64> v = part[p].template bit_cast_view<uint32_t>();
                es::simd<uint32_t, 64> o = voff + uint32_t((p * 2 + ht) * 8 * kTileBytes + n * 4);
#pragma unroll
                for (int k = 0; k < 4; ++k)
                    es::slm_scatter<uint32_t, 16>(o.template select<16, 1>(16 * k), v.template select<16, 1>(16 * k));
            }
            es::simd<float, 1> wv = iw[size_t(m) * kIdxHeads + h] * inv;
            es::slm_scatter<float, 1>(es::simd<uint32_t, 1>(kQBytes + h * 4), wv);
        }
        es::barrier();
        es::simd<float, 32> iws = es::slm_block_load<float, 32>(kQBytes);
        const int visible = (pos0 + m + 1) / ratio;
        const int32_t* list = restricted ? ids + off + block_offset : nullptr;
        for (int j = 0; j < iters; ++j) {
            const int i0 = ((w * iters + j) * kThreads + tid) * kRows;
            if (i0 >= count) break;
            es::simd<hf, kRows * 128> keys;
            es::simd<int32_t, kRows> row;
            es::simd<uint16_t, kRows> live;
#pragma unroll
            for (int k = 0; k < kRows; ++k) {
                const int i = i0 + k;
                const int r = i < count ? detail::candidate_row(list, base + i, bs, n_comp) : n_comp;
                const bool ok = i < count && r < visible;
                row[k] = r;
                live[k] = ok;
                if constexpr (FP4) {
                    if (ok) keys.template select<128, 1>(k * 128) = dsv41_kv_fp4::dequant_idx_row_to_hf(
                        comp.data + size_t(r) * dsv41_kv_fp4::kIdxDataBytes, comp.scale[r]);
                    else keys.template select<128, 1>(k * 128) = hf(0.0f);
                } else if (ok) keys.template select<128, 1>(k * 128) =
                    es::block_load<hf, 128>(comp + size_t(r) * kCompRowHalfs + kHeadDim, a16);
                else keys.template select<128, 1>(k * 128) = hf(0.0f);
            }
            es::simd<float, kRows * 16> acc[2];
            acc[0] = 0.0f;
            acc[1] = 0.0f;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                es::simd<hf, kRows * 16> a;
#pragma unroll
                for (int r = 0; r < kRows; ++r)
                    a.template select<16, 1>(r * 16) = keys.template select<16, 1>(r * 128 + c * 16);
#pragma unroll
                for (int p = 0; p < kParts; ++p) {
#pragma unroll
                    for (int ht = 0; ht < 2; ++ht) {
                        const es::simd<hf, 256> b =
                            es::slm_block_load<hf, 256>(((p * 2 + ht) * 8 + c) * kTileBytes);
                        acc[ht] = xmx::dpas<8, kRows, float>(acc[ht], b, a);
                    }
                }
            }
            es::simd<float, kRows> sc;
#pragma unroll
            for (int r = 0; r < kRows; ++r) {
                const es::simd<float, 16> d0 = acc[0].template select<16, 1>(r * 16);
                const es::simd<float, 16> d1 = acc[1].template select<16, 1>(r * 16);
                const es::simd<float, 16> w0 = iws.template select<16, 1>(0), w1 = iws.template select<16, 1>(16);
                const es::simd<float, 16> v = es::max<float>(d0, 0.0f) * w0 + es::max<float>(d1, 0.0f) * w1;
                sc[r] = detail::esimd_sum16(v);
            }
            sc.merge(es::simd<float, kRows>(detail::neg_inf), live == 0);
            if (i0 + kRows <= count) {
                es::block_store<float, kRows>(scores + off + i0, sc);
                es::block_store<int32_t, kRows>(ids + off + i0, row);
            } else {
                for (int k = 0; k < count - i0; ++k) {
                    scores[off + i0 + k] = sc[k];
                    ids[off + i0 + k] = row[k];
                }
            }
        }
    }
};

// Wave-28X (B70_DSV41_TOPK_DPAS_BATCH): TopkDpasScorer<true> for many queries on unrestricted, contiguous rows. The
// operands are swapped: a thread keeps eight heads of one query in registers as the DPAS rows, and the work-group
// stages every 16 keys once in SLM, as the VNNI operand a transposed 2D load returns. One key load then serves NQ
// queries, an SLM read two DPAS, and a query is split once per iters * kRows keys.
// Bit-identical to TopkDpasScorer<true>: the products and their order along the dims are the same, and thread p of a
// query owns the heads p + 4 r, a whole subtree of the v[n] pairing and esimd_sum16, so that it leaves s4[p].
// Masked (Wave-30E, B70_DSV41_TOPK_RESTRICTED_FAST): rows of eight-row blocks that are not in the query's bitmap at
// ids + t * stride + mask_off score as missing (-inf, ID n_comp). Neither their dot products nor, when no query of the
// work-group wants them, their keys are touched.
// FP4 (Wave-31): the staged tile is dequantized from the index planes of a slab: 128 bytes and 16 scale words per tile.
template<int NQ, int KB, bool Masked = false, bool FP4 = false>
struct TopkDpasBatchScorer {
    static constexpr int P = 4, kThreads = NQ * P, kRows = KB * 16;   // threads per query, keys per step
    static_assert(kIdxHeads == 8 * P && kIdxDim == 128 && KB % P == 0);
    static constexpr uint32_t kTile = 512, kKeys = KB * 8 * kTile, kSums = NQ * KB * P * 64;
    static constexpr uint32_t kSlm = 2 * (kKeys + kSums);
    static constexpr int kTile32 = detail::kTile / 256;   // bitmap words per tile, one bit per eight rows

    IdxSrc<FP4> comp;
    const float *iq, *iw;
    float* scores;
    int32_t* ids;
    int pos0, first, ratio, n_comp, base, count, stride, wgs, iters, batch, mask_off = 0;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        using hf = sycl::half;
        namespace esx = sycl::ext::intel::experimental::esimd;
        constexpr auto a16 = es::properties{es::alignment<16>};
        constexpr auto a64 = es::properties{es::alignment<64>};
        es::slm_init<kSlm>();
        const int g = it.get_group(0), tid = it.get_local_id(0);
        const int w = g % wgs, t0 = g / wgs * NQ, qi = tid / P, part = tid % P, t = t0 + qi, m = first + t;
        const bool live = t < batch;   // the others still stage keys and meet every barrier
        const int visible = live ? (pos0 + m + 1) / ratio : 0;
        const int max_vis = (pos0 + first + std::min(t0 + NQ, batch)) / ratio;

        es::simd<hf, 128> a[8][2];   // [dims / 16][hi, lo]: 8 heads x 16 dims
        es::simd<float, 8> iws = 0.0f;
        if (live) {
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                // The scaling and split of TopkDpasScorer.
                const size_t h = size_t(m) * kIdxHeads + part + r * P;
                const es::simd<float, 128> qf = es::block_load<float, 128>(iq + h * kIdxDim, a16);
                const float mx = es::hmax<float>(es::abs<float>(qf));
                const uint32_t bits = std::bit_cast<uint32_t>(mx);
                int e = 0;
                if (mx > 0.0f && (bits >> 23) < 255u)
                    e = std::min(126, std::max(-114, 15 - (int((bits >> 23) & 0xffu) - 126)));
                const float scale = std::bit_cast<float>(uint32_t(e + 127) << 23);
                const float inv = std::bit_cast<float>(uint32_t(127 - e) << 23);
                const es::simd<float, 128> qs = qf * scale;
                es::simd<hf, 128> hi(qs), lo(qs - es::simd<float, 128>(hi));
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    a[c][0].template select<16, 1>(r * 16) = hi.template select<16, 1>(c * 16);
                    a[c][1].template select<16, 1>(r * 16) = lo.template select<16, 1>(c * 16);
                }
                iws[r] = iw[h] * inv;
            }
        }

        const int i0 = w * iters * kRows;
        const int steps = std::min(iters, (count - i0 + kRows - 1) / kRows);
        es::simd<uint32_t, kTile32> own = 0u, all = 0u;   // the tile's block bits: this query's, and the work-group's
        if constexpr (Masked) {
#pragma unroll
            for (int j = 0; j < NQ; ++j) {
                if (t0 + j >= batch) break;
                const es::simd<uint32_t, kTile32> bits = es::block_load<uint32_t, kTile32>(
                    reinterpret_cast<const uint32_t*>(ids) + size_t(t0 + j) * stride + mask_off + base / 256);
                all |= bits;
                if (j == qi) own = bits;
            }
        }
        // The two blocks of 16 keys from row base + i.
        const auto pair_bits = [&](const es::simd<uint32_t, kTile32>& bits, int i) SYCL_ESIMD_FUNCTION -> uint32_t {
            if constexpr (!Masked) return 3u;
            else return (uint32_t(bits[i >> 8]) >> ((i >> 3) & 31)) & 3u;
        };
        const unsigned width = (FP4 ? dsv41_kv_fp4::kIdxDataBytes : kCompRowHalfs * 2) - 1, height = unsigned(n_comp) - 1u;
        // Step s of this query, one key block per thread. Its four partial sums are behind a barrier.
        const auto finish = [&](int s) SYCL_ESIMD_FUNCTION {
#pragma unroll
            for (int kb = part; kb < KB; kb += P) {
                const int i = i0 + s * kRows + kb * 16;
                if (!live || i >= count) return;
                es::simd<int32_t, 16> row(base + i, 1);
                es::simd<float, 16> sc = detail::neg_inf;
                const uint32_t in = pair_bits(own, i);
                if (base + i < visible && in) {
                    es::simd<float, 64> s4 = es::slm_block_load<float, 64>(
                        2 * kKeys + uint32_t(s & 1) * kSums + uint32_t(qi * KB + kb) * 256, a64);
                    es::simd<float, 32> s2 = s4.template select<32, 1>(0) + s4.template select<32, 1>(32);
                    sc = s2.template select<16, 1>(0) + s2.template select<16, 1>(16);
                    sc.merge(es::simd<float, 16>(detail::neg_inf), row >= visible);
                }
                if constexpr (Masked) {
                    if (!(in & 1u)) row.template select<8, 1>(0) = n_comp, sc.template select<8, 1>(0) = detail::neg_inf;
                    if (!(in & 2u)) row.template select<8, 1>(8) = n_comp, sc.template select<8, 1>(8) = detail::neg_inf;
                }
                const size_t o = size_t(t) * stride + i;
                if (i + 16 <= count) {
                    es::block_store<float, 16>(scores + o, sc);
                    es::block_store<int32_t, 16>(ids + o, row);
                } else {
#pragma unroll 1
                    for (int k = 0; k < count - i; ++k) {
                        scores[o + k] = sc[k];
                        ids[o + k] = row[k];
                    }
                }
            }
        };

        // Two buffers each for keys and sums: a barrier publishes keys s and sums s - 1, and retires the readers of
        // the buffers that step s + 1 writes.
#pragma unroll 1
        for (int s = 0; s < steps; ++s) {
            const int r0 = base + i0 + s * kRows;
            const uint32_t buf = uint32_t(s & 1) * kKeys;
            const bool any = r0 < max_vis;   // the same for the whole work-group
            if (any) {
#pragma unroll 1
                for (int u = tid; u < KB * 8; u += kThreads) {
                    if (!pair_bits(all, r0 - base + u / 8 * 16)) continue;
                    // Dims 2 p, 2 p + 1 of 16 keys are dwords p * 16 + key. Rows from n_comp on read as zero.
                    es::simd<uint32_t, 128> v;
                    if constexpr (FP4) {
                        const int row = r0 + u / 8 * 16;
                        if (row >= n_comp) continue;   // finish() does not look at these keys
                        es::simd<uint32_t, 32> codes = esx::lsc_load_2d<uint32_t, 2, 16, 1, true, false>(
                            reinterpret_cast<const uint32_t*>(comp.data), width, height, width, u % 8 * 2, row);
                        // row is a multiple of 16: a whole cache line when row + 16 <= n_comp, masked gather on the final partial group.
                        es::simd<uint32_t, 16> sc;
                        if (row + 16 <= n_comp) {
                            sc = es::block_load<uint32_t, 16>(comp.scale + row, a64);
                        } else {
                            const es::simd<uint32_t, 16> idx(0, 1);
                            const es::simd_mask<16> m = idx < uint32_t(n_comp - row);
                            sc = es::gather<uint32_t, 16>(comp.scale + row, idx * 4u, m, 0u);
                        }
                        sc = (sc >> uint32_t(u % 8 / 2 * 8)) & 255u;
                        const es::simd<float, 16> sd = dsv41_kv_fp4::e8m0_scale_esimd(sc);
                        const es::simd<float, 32> sd2 = sd.template replicate_vs_w_hs<16, 1, 2, 0>(0);
#pragma unroll
                        for (int p = 0; p < 8; ++p) {
                            const es::simd<uint32_t, 16> b = (codes.template select<16, 1>(p / 4 * 16) >> uint32_t(p % 4 * 8)) & 255u;
                            es::simd<uint32_t, 16> raw = ((b & 0x07u) << 9) ^ ((b & 0x08u) << 12) ^
                                                         ((b & 0x70u) << 21) ^ ((b & 0x80u) << 24);
                            const es::simd<float, 32> f(raw.template bit_cast_view<hf>().read());
                            es::simd<hf, 32> h(es::simd<float, 32>((f * dsv41_kv_fp4::kE2m1Scale) * sd2));
                            v.template select<16, 1>(p * 16) = h.template bit_cast_view<uint32_t>();
                        }
                    } else {
                        v = esx::lsc_load_2d<uint32_t, 8, 16, 1, true, false>(
                            reinterpret_cast<const uint32_t*>(comp), width, height, width,
                            kHeadDim / 2 + u % 8 * 8, r0 + u / 8 * 16);
                    }
                    es::slm_block_store<uint32_t, 64>(buf + u * kTile, v.template select<64, 1>(0), a64);
                    es::slm_block_store<uint32_t, 64>(buf + u * kTile + 256, v.template select<64, 1>(64), a64);
                }
            }
            es::barrier();
            if (s) finish(s - 1);
            if (!any || !live) continue;
#pragma unroll 1
            for (int kb = 0; kb < KB; ++kb) {
                if (!pair_bits(own, r0 - base + kb * 16)) continue;
                es::simd<float, 128> acc = 0.0f;
#pragma unroll
                for (int c = 0; c < 8; ++c) {
                    const uint32_t o = buf + uint32_t(kb * 8 + c) * kTile;
                    es::simd<hf, 256> b;
                    b.template select<128, 1>(0) = es::slm_block_load<hf, 128>(o, a64);
                    b.template select<128, 1>(128) = es::slm_block_load<hf, 128>(o + 256, a64);
                    acc = xmx::dpas<8, 8, float>(acc, b, a[c][0]);
                    acc = xmx::dpas<8, 8, float>(acc, b, a[c][1]);
                }
                const auto pair = [&](int r) SYCL_ESIMD_FUNCTION {   // v[part + 4 r]: heads n and n + 16
                    const es::simd<float, 16> d0 = acc.template select<16, 1>(r * 16);
                    const es::simd<float, 16> d1 = acc.template select<16, 1>((r + 4) * 16);
                    const es::simd<float, 16> w0 = iws.template replicate_w<16, 1>(r), w1 = iws.template replicate_w<16, 1>(r + 4);
                    return es::simd<float, 16>(es::max<float>(d0, 0.0f) * w0 + es::max<float>(d1, 0.0f) * w1);
                };
                const es::simd<float, 16> v0 = pair(0), v1 = pair(1), v2 = pair(2), v3 = pair(3);
                const es::simd<float, 16> s80 = v0 + v2, s81 = v1 + v3;
                es::slm_block_store<float, 16>(2 * kKeys + uint32_t(s & 1) * kSums + uint32_t((qi * KB + kb) * P + part) * 64,
                                               s80 + s81, a64);
            }
        }
        es::barrier();
        if (steps > 0) finish(steps - 1);
    }
};
inline constexpr int kTopkBatchMin = 96;
inline constexpr int kTopkMaskedMaxRows = 65536;   // the masked scorer still walks every row
// Key spans per eight queries: about 64 work-groups of 32 threads fill the card once.
inline int topk_batch_wgs(int batch) { return std::max(1, 64 / ceil_div(batch, 8)); }
template<int NQ = 8, int KB = 4, bool Masked = false, bool FP4 = false>
inline void submit_topk_batch(sycl::queue& q, IdxSrc<FP4> comp, const float* iq, const float* iw, float* scores,
                              int32_t* ids, int pos0, int first, int ratio, int n_comp, int base, int count, int stride,
                              int batch, int wgs, int mask_off = 0) {
    using S = TopkDpasBatchScorer<NQ, KB, Masked, FP4>;
    wgs = std::min(wgs, ceil_div(count, S::kRows));
    const int iters = ceil_div(count, S::kRows * wgs), groups = ceil_div(batch, NQ) * wgs;
    q.parallel_for(sycl::nd_range<1>{size_t(groups) * S::kThreads, size_t(S::kThreads)},
                   S{comp, iq, iw, scores, ids, pos0, first, ratio, n_comp, base, count, stride, wgs, iters, batch, mask_off});
}

// Wave-30E (B70_DSV41_TOPK_FAST_MERGE): Merge::run for rows, by selection instead of sorting. A tile lists its rows in
// ascending ID order (missing ones, ID >= limit, anywhere), and every ID is above the carry's. So the ID tie-break of
// key() is the position, the `keep` winners are those above one threshold rank plus the first few equal to it, and
// compacting them in place leaves them in the order topk_sorted_out wants. The carry is kept in that order too, not by
// score. NT threads per query hold all keys in registers and agree on the threshold through SLM counts.
template<int NT>
struct TopkSelectKernel {
    static constexpr int kC = kTopK / NT, kN = kC + detail::kTile / NT, kV = kN / 32, P = 3;
    static_assert(kC % 32 == 0 && kN % 32 == 0);
    static constexpr uint32_t kSlm = 2 * NT * 16;

    float* scores;
    int32_t *ids, *out;   // out: [batch, keep] on the last tile, else null (the carry is rewritten)
    int count, keep, limit, stride;
    bool carry;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>};
    }

    // Every thread's four words, [thread][word]. Two buffers: the readers of one may still run while the other is written.
    static es::simd<uint32_t, NT * 4> exchange(int tid, int& round, es::simd<uint32_t, 4> v) SYCL_ESIMD_FUNCTION {
        const uint32_t buf = uint32_t(round++ & 1) * NT * 16;
        es::slm_block_store<uint32_t, 4>(buf + tid * 16, v, es::properties{es::alignment<16>});
        es::barrier();
        return es::slm_block_load<uint32_t, NT * 4>(buf, es::properties{es::alignment<16>});
    }
    static uint32_t total(es::simd<uint32_t, NT * 4> x, int word) SYCL_ESIMD_FUNCTION {
        const es::simd<uint32_t, NT> v = x.template select<NT, 4>(word);
        return es::reduce<uint32_t>(v, std::plus<>());
    }

    void operator()(sycl::nd_item<1> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<kSlm>();
        const int t = it.get_group(0), tid = it.get_local_id(0);
        float* const s = scores + size_t(t) * stride;
        int32_t* const id = ids + size_t(t) * stride;
        int round = 0;

        // [0, kC) carry, [kC, kN) tile. Missing keys have rank 0 and no live bit.
        es::simd<uint32_t, kN> bits, rank;
        es::simd<int32_t, kN> row;
        es::simd<uint32_t, kV> live;
#pragma unroll
        for (int v = 0; v < kV; ++v) {
            const bool old = v < kC / 32;
            const int i = old ? tid * kC + v * 32 : tid * (kN - kC) + v * 32 - kC;
            const int end = old ? (carry ? keep : 0) : count, at = old ? detail::kTile + i : i;
            if (i >= end) {
                rank.template select<32, 1>(v * 32) = 0u;
                row.template select<32, 1>(v * 32) = limit;
                bits.template select<32, 1>(v * 32) = 0u;
                live[v] = 0u;
                continue;
            }
            es::simd<uint32_t, 32> b = es::block_load<uint32_t, 32>(reinterpret_cast<const uint32_t*>(s) + at);
            const es::simd<int32_t, 32> r = es::block_load<int32_t, 32>(id + at);
            const es::simd<int32_t, 32> index(i, 1);
            const es::simd_mask<32> ok = (r < limit) & (index < end);
            b.merge(0u, (b & 0x7fffffffu) == 0u);   // key()'s signed zero
            es::simd<uint32_t, 32> k = b ^ 0x80000000u;
            k.merge(~b, b >= 0x80000000u);
            k.merge(k, es::simd<uint32_t, 32>(0u), ok);
            rank.template select<32, 1>(v * 32) = k;
            row.template select<32, 1>(v * 32) = r;
            bits.template select<32, 1>(v * 32) = b;
            live[v] = es::pack_mask(ok);
        }

        // Live keys, the highest rank and the lowest one of the carry.
        const auto lives = [&](int from, int to) SYCL_ESIMD_FUNCTION {
            uint32_t n = 0;
#pragma unroll
            for (int v = from; v < to; ++v) n += es::cbit(uint32_t(live[v]));
            return n;
        };
        es::simd<uint32_t, 4> mine;
        mine[0] = lives(0, kC / 32);
        mine[1] = lives(kC / 32, kV);
        mine[2] = es::hmax<uint32_t>(rank);
        mine[3] = es::hmin<uint32_t>(es::simd<uint32_t, kC>(rank.template select<kC, 1>(0)));
        es::simd<uint32_t, NT * 4> x = exchange(tid, round, mine);
        const uint32_t old = total(x, 0), n_live = old + total(x, 1), want = std::min(n_live, uint32_t(keep));

        // The highest rank lo with at least `want` live keys at or above it. A full carry bounds it from below.
        uint32_t lo = 0u, hi = es::hmax<uint32_t>(es::simd<uint32_t, NT>(x.template select<NT, 4>(2)));
        bool exact = n_live == want;   // rank >= lo picks the winners without ties
        if (!exact) {
            const bool full = old == uint32_t(keep);
            if (full) lo = es::hmin<uint32_t>(es::simd<uint32_t, NT>(x.template select<NT, 4>(3)));
            bool probe = full;   // is anything of the tile above the carry at all?
#pragma unroll 1
            while (lo < hi || probe) {
                const uint32_t step = (hi - lo) / (P + 1);
                uint32_t piv[4];
                piv[0] = lo;
#pragma unroll
                for (int p = 1; p <= P; ++p) piv[p] = step ? lo + step * p : (uint32_t(p) <= hi - lo ? lo + p : hi);
                const auto at_least = [&](uint32_t pv) SYCL_ESIMD_FUNCTION {
                    es::simd<uint16_t, 32> n = uint16_t(0);
#pragma unroll
                    for (int v = 0; v < kV; ++v) {
                        const es::simd<uint32_t, 32> k = rank.template select<32, 1>(v * 32);
                        n.merge(n + uint16_t(1), k >= pv);
                    }
                    return uint32_t(es::reduce<uint16_t>(n, std::plus<>()));
                };
                mine[0] = probe ? at_least(piv[0]) : 0u;
#pragma unroll
                for (int p = 1; p <= P; ++p) mine[p] = at_least(piv[p]);
                x = exchange(tid, round, mine);
                if (probe && total(x, 0) == want) {
                    exact = true;
                    break;
                }
                probe = false;
                uint32_t below = hi;
#pragma unroll
                for (int p = 1; p <= P; ++p) {
                    const uint32_t c = total(x, p);
                    if (c >= want) {
                        lo = std::max(lo, piv[p]);
                        exact = exact || (c == want && piv[p] == lo);
                    } else {
                        below = std::min(below, piv[p] - 1u);
                    }
                }
                if (exact) break;
                hi = below;
            }
        }

        // Winners: all live keys above lo, then the first ones equal to it. With `exact` they are all "above".
        es::simd<uint32_t, kV> gt, eq;
#pragma unroll
        for (int v = 0; v < kV; ++v) {
            const es::simd<uint32_t, 32> k = rank.template select<32, 1>(v * 32);
            const uint32_t ge = es::pack_mask(k >= lo) & uint32_t(live[v]);
            const uint32_t same = exact ? 0u : es::pack_mask(k == lo) & ge;
            gt[v] = ge & ~same;
            eq[v] = same;
        }
        const auto ones = [&](const es::simd<uint32_t, kV>& m, int from, int to) SYCL_ESIMD_FUNCTION {
            uint32_t n = 0;
#pragma unroll
            for (int v = from; v < to; ++v) n += es::cbit(uint32_t(m[v]));
            return n;
        };
        mine[0] = ones(gt, 0, kC / 32);
        mine[1] = ones(gt, kC / 32, kV);
        mine[2] = ones(eq, 0, kC / 32);
        mine[3] = ones(eq, kC / 32, kV);
        x = exchange(tid, round, mine);
        // No key of the tile wins: the carry stands.
        if (!out && old == uint32_t(keep) && total(x, 1) == 0u && total(x, 0) + total(x, 2) >= want) return;
        uint32_t ties = want - total(x, 0) - total(x, 1), slot = 0, first_slot[2] = {}, my_ties[2] = {};
#pragma unroll
        for (int part = 0; part < 2; ++part)
#pragma unroll
            for (int u = 0; u < NT; ++u) {
                const uint32_t g = x[u * 4 + part], e = std::min(ties, uint32_t(x[u * 4 + 2 + part]));
                if (u == tid) first_slot[part] = slot, my_ties[part] = e;
                slot += g + e;
                ties -= e;
            }

        int32_t* const dst = out ? out + size_t(t) * keep : id + detail::kTile;
        float* const dst_s = s + detail::kTile;
        const es::simd<uint32_t, 16> lane(0u, 1u);
        const es::simd<uint32_t, 16> under = (es::simd<uint32_t, 16>(1u) << lane) - 1u;
#pragma unroll 1
        for (int h = 0; h < kV * 2; ++h) {
            const int part = h >= kC / 16;
            const uint32_t sh = (h & 1) * 16;
            uint32_t win = (uint32_t(gt[h >> 1]) >> sh) & 0xffffu;
            const uint32_t e = (uint32_t(eq[h >> 1]) >> sh) & 0xffffu;
            if (e && my_ties[part]) {
                const es::simd<uint32_t, 16> before = es::cbit(es::simd<uint32_t, 16>(under & e));
                const uint32_t take = es::pack_mask(before < my_ties[part]) & e;
                win |= take;
                my_ties[part] -= es::cbit(take);
            }
            if (!win) continue;
            const es::simd<uint32_t, 16> to = (es::cbit(es::simd<uint32_t, 16>(under & win)) + first_slot[part]) * 4u;
            const es::simd_mask<16> on = (es::simd<uint32_t, 16>(win) >> lane & 1u) != 0u;
            es::scatter<int32_t, 16>(dst, to, es::simd<int32_t, 16>(row.template select<16, 1>(h * 16)), on);
            if (!out)
                es::scatter<uint32_t, 16>(reinterpret_cast<uint32_t*>(dst_s), to,
                                          es::simd<uint32_t, 16>(bits.template select<16, 1>(h * 16)), on);
            first_slot[part] += es::cbit(win);
        }
        if (want < uint32_t(keep)) {
#pragma unroll 1
            for (int j = tid * kC; j < (tid + 1) * kC; j += 16) {
                const es::simd<uint32_t, 16> to(uint32_t(j), 1u);
                const es::simd_mask<16> on = (to >= want) & (to < uint32_t(keep));
                es::scatter<int32_t, 16>(dst, to * 4u, es::simd<int32_t, 16>(limit), on);
                if (!out) es::scatter<float, 16>(dst_s, to * 4u, es::simd<float, 16>(detail::neg_inf), on);
            }
        }
    }
};

// Merge::run for the block maxima, whose order (best first) is an output. The carry is sorted already: rank the at most
// 256 new keys against each other and against the carry, and move each key once. Equal scores go by position, the carry
// first: its block IDs are the lower ones. A maximum is never NaN, so rank 0 is free for a missing key.
// Both barriers fence global memory too: IGC (2026.1) turns a local-only second one into a bare SLM fence, without the
// barrier message, and lanes then read `sorted` before it is written.
inline constexpr int kPoolNew = 256;
inline void submit_topk_pool(sycl::queue& q, float* scores, int32_t* ids, int32_t* cand_out, const Merge& row0, int pos0,
                             int first, int ratio, int stride, int batch) {
    q.submit([&](sycl::handler& h) {
        sycl::local_accessor<uint32_t, 1> fresh(kPoolNew, h), sorted(kPoolNew, h), old(row0.keep, h);
        h.parallel_for(sycl::nd_range<1>{size_t(batch) * 256, 256}, Kernel{[=](sycl::nd_item<1> it) {
            constexpr int kOwn = kCandTopKBlocks / 256;
            const int t = it.get_group(0), lid = it.get_local_linear_id(), n = row0.count, keep = row0.keep;
            Merge op = row0;
            op.visible = (pos0 + first + t + 1) / ratio;
            float* const s = scores + size_t(t) * stride;
            int32_t* const id = ids + size_t(t) * stride;
            const uint32_t mine = lid < n ? uint32_t(op.read(lid, s, id) >> 32) : 0u;
            fresh[lid] = mine;
            uint32_t rank[kOwn];
            int32_t block[kOwn];
#pragma unroll
            for (int j = 0; j < kOwn; ++j) {
                const int i = lid + j * 256;
                block[j] = op.base && i < keep ? id[op.offset + i] : op.limit;
                rank[j] = block[j] < op.limit ? uint32_t(key(s[op.offset + i], 0) >> 32) : 0u;
                if (i < keep) old[i] = rank[j];
            }
            it.barrier(sycl::access::fence_space::global_and_local);   // retire the reads of the old carry
            int above = 0;
            if (lid < n) {
                for (int j = 0; j < n; ++j) {
                    const uint32_t r = fresh[j];
                    above += r > mine || (r == mine && j < lid);
                }
                sorted[above] = mine;
            }
            it.barrier(sycl::access::fence_space::global_and_local);
            const auto before = [](const auto& list, int size, uint32_t r) {   // entries >= r of a descending list
                int lo = 0;
                for (int step = kCandTopKBlocks; step; step /= 2)
                    if (lo + step <= size && list[lo + step - 1] >= r) lo += step;
                return lo;
            };
            const auto put = [&](int slot, uint32_t r, int block_id) {
                if (slot >= keep) return;
                if (cand_out) {
                    cand_out[size_t(first + t) * keep + slot] = block_id;
                } else {
                    id[op.offset + slot] = block_id;
                    s[op.offset + slot] = r ? key_score(uint64_t(r) << 32) : neg_inf;
                }
            };
            if (lid < n) put(above + before(old, keep, mine), mine, op.base / op.bs + lid);
#pragma unroll
            for (int j = 0; j < kOwn; ++j) {
                const int i = lid + j * 256;
                if (i < keep) put(i + before(sorted, n, rank[j] + 1u), rank[j], block[j]);
            }
        }});
    });
}
#endif // B70_XE_LPG
} // namespace detail

inline void rms_norm_f32(sycl::queue& q, const float* x, const float* w, float* y,
                         int M, int dim, float eps = 1e-20f) {
    detail::ordered(q);
    detail::require(M > 0 && dim > 0 && detail::valid_eps(eps), "DSV41 invalid RMSNorm");
    const size_t n = detail::product(M, dim);
    detail::check_buffers({{y, n}}, {{x, x == y ? 0 : n}, {w, size_t(dim)}});
    q.submit([&](sycl::handler& h) {
        detail::LocalFloats partial(16, h);
        h.parallel_for(sycl::nd_range<1>{size_t(M) * 256, 256}, detail::Kernel{[=](sycl::nd_item<1> it) {
            const size_t lane = it.get_local_linear_id(), off = it.get_group(0) * dim;
            float ss = 0;
            for (size_t i = lane; i < size_t(dim); i += 256) ss += x[off + i] * x[off + i];
            const float r = 1.0f / sycl::sqrt(detail::sum256(it, partial, ss) / dim + eps);
            for (size_t i = lane; i < size_t(dim); i += 256) y[off + i] = (x[off + i] * r) * w[i];
        }});
    });
}

inline void scale_f32(sycl::queue& q, float* x, size_t n, float scale) {
    detail::ordered(q);
    detail::require(n && std::isfinite(scale), "DSV41 invalid scale");
    detail::check_buffers({{x, n}});
    detail::elements(q, n, [=](size_t i) { x[i] *= scale; });
}

inline void matmul_f32_f32acc(sycl::queue& q, const float* W_nk, const float* X_mk, float* Y_mn,
                              int M, int N, int K, const float* bias_n = nullptr,
                              bool slm_tiled = false, bool esimd_exact = false, bool dpas_balanced = false,
                              bool dpas_slm = true) {
    detail::ordered(q);
    const auto path = detail::validate_matmul_f32(W_nk, X_mk, Y_mn, M, N, K, bias_n, slm_tiled, esimd_exact,
                                                  dpas_balanced, dpas_slm);
#ifndef B70_XE_LPG
    if (path == detail::F32Path::dpas_slm_balanced) {
        using Tile = detail::MatmulF32DpasSlmBalancedKernel;
        const size_t mg = detail::ceil_div(M, Tile::rows), ng = detail::ceil_div(N, Tile::cols);
        q.parallel_for(sycl::nd_range<2>{{mg * 4, ng * 4}, {4, 4}},
                       Tile{W_nk, X_mk, Y_mn, bias_n, size_t(M), size_t(N), size_t(K)});
        return;
    }
    if (path == detail::F32Path::dpas_balanced) {
        const size_t mg = detail::ceil_div(M, 32), ng = detail::ceil_div(N, 16);
        q.parallel_for(sycl::nd_range<2>{{mg * 4, ng}, {4, 1}},
                       detail::MatmulF32DpasBalancedKernel{W_nk, X_mk, Y_mn, bias_n, size_t(M), size_t(N), size_t(K)});
        return;
    }
#endif
    if (path == detail::F32Path::esimd) {
        using detail::launch_matmul_f32_esimd;
        if (M < 16) {
            if (M == 1 || N < 64) return launch_matmul_f32_esimd<1, 1, 0>(q, W_nk, X_mk, Y_mn, M, N, K, bias_n);
            return launch_matmul_f32_esimd<2, 1, 0>(q, W_nk, X_mk, Y_mn, M, N, K, bias_n);
        }
        if (N <= 64) return launch_matmul_f32_esimd<2, 1, 2>(q, W_nk, X_mk, Y_mn, M, N, K, bias_n);
        if (M < 64) return launch_matmul_f32_esimd<2, 2, 4>(q, W_nk, X_mk, Y_mn, M, N, K, bias_n);
        return launch_matmul_f32_esimd<4, 4, 4>(q, W_nk, X_mk, Y_mn, M, N, K, bias_n);
    }
    if (path == detail::F32Path::slm) {
        if (M <= 8) return detail::launch_matmul_f32_slm<8>(q, W_nk, X_mk, Y_mn, M, N, K, bias_n);
        if (M <= 16) return detail::launch_matmul_f32_slm<16>(q, W_nk, X_mk, Y_mn, M, N, K, bias_n);
        return detail::launch_matmul_f32_slm<32>(q, W_nk, X_mk, Y_mn, M, N, K, bias_n);
    }
    constexpr size_t wg_sg = 8, local_size = wg_sg * 16;
    const size_t row_blocks = (size_t(M) + 3) / 4;
    const size_t total_sg = detail::product(row_blocks, size_t(N));
    const size_t global_threads = detail::product((total_sg - 1) / wg_sg + 1, local_size);
    q.parallel_for(sycl::nd_range<1>{global_threads, local_size}, detail::Kernel{[=](sycl::nd_item<1> it) {
        const auto sg = it.get_sub_group();
        const size_t sg_id = size_t(it.get_group(0)) * wg_sg + sg.get_group_linear_id();
        if (sg_id >= total_sg) return;
        const size_t lane = sg.get_local_linear_id();
        const int m0 = int(sg_id / size_t(N)) * 4;
        const size_t n = sg_id % size_t(N);
        const int cnt = sycl::min(4, M - m0);
        const float* x0 = X_mk + size_t(m0) * K;
        const float* x1 = cnt > 1 ? x0 + K : x0;
        const float* x2 = cnt > 2 ? x0 + 2 * size_t(K) : x0;
        const float* x3 = cnt > 3 ? x0 + 3 * size_t(K) : x0;
        const float* w = W_nk + n * size_t(K);

        // Share only the weight load. Each row keeps the M=1 lane order and reduction.
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        for (size_t d = lane; d < size_t(K); d += 16) {
            const float wv = w[d];
            d0 += x0[d] * wv;
            if (cnt > 1) d1 += x1[d] * wv;
            if (cnt > 2) d2 += x2[d] * wv;
            if (cnt > 3) d3 += x3[d] * wv;
        }
        d0 = detail::sum16(sg, d0);
        if (cnt > 1) d1 = detail::sum16(sg, d1);
        if (cnt > 2) d2 = detail::sum16(sg, d2);
        if (cnt > 3) d3 = detail::sum16(sg, d3);
        if (lane == 0) {
            const float b = bias_n ? bias_n[n] : 0.0f;
            float* y = Y_mn + size_t(m0) * N + n;
            y[0] = bias_n ? d0 + b : d0;
            if (cnt > 1) y[N] = bias_n ? d1 + b : d1;
            if (cnt > 2) y[2 * size_t(N)] = bias_n ? d2 + b : d2;
            if (cnt > 3) y[3 * size_t(N)] = bias_n ? d3 + b : d3;
        }
    }});
}

struct RopeLast64F32FastKernel {
    float* x;
    int pos0;
    const int32_t* pos_dev;
    detail::Rope rope;
    int M, n_heads, head_dim;
    bool forward;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const int m = static_cast<int>(it.get_group(0));
        if (m >= M) return;
        const int pair = static_cast<int>(it.get_local_linear_id());
        const int pos = pos_dev ? pos_dev[m] : pos0 + m;
        const float theta = rope.angle(pos, pair);
        const float c = sycl::cos(theta) * rope.magnitude;
        const float s_raw = sycl::sin(theta) * rope.magnitude;
        const float s = forward ? s_raw : -s_raw;
        float* base = x + (size_t(m) * size_t(n_heads)) * size_t(head_dim) + (head_dim - kRopeDim) + 2 * pair;
        for (int h = 0; h < n_heads; ++h) {
            detail::rotate(base + size_t(h) * size_t(head_dim), c, s);
        }
    }
};

inline void rope_last64_inplace_f32(sycl::queue& q, float* x, int pos0, const int32_t* pos_dev,
                                     int M, int n_heads, int head_dim, int ratio, bool forward,
                                     bool fast_hoist = true) {
    detail::ordered(q);
    detail::require(M > 0 && n_heads > 0 && head_dim >= kRopeDim && head_dim % 2 == 0,
                    "DSV41 invalid RoPE shape");
    if (!pos_dev) detail::end_pos(pos0, M);
    const auto rope = detail::resolve_rope(ratio);
    const size_t vectors = detail::product(M, n_heads);
    detail::check_buffers({{x, detail::product(vectors, head_dim)}}, {{pos_dev, pos_dev ? size_t(M) : 0}});
    if (fast_hoist && n_heads >= 4 && M >= 128) {
        q.parallel_for(
            sycl::nd_range<1>{size_t(M) * 32u, 32u},
            RopeLast64F32FastKernel{x, pos0, pos_dev, rope, M, n_heads, head_dim, forward});
        return;
    }
    detail::elements(q, vectors * 32, [=](size_t i) {
        const int m = (i / 32) / n_heads;
        const int pos = pos_dev ? pos_dev[m] : pos0 + m;
        const float theta = rope.angle(pos, i % 32);
        const float c = sycl::cos(theta) * rope.magnitude, s = sycl::sin(theta) * rope.magnitude;
        detail::rotate(x + (i / 32) * head_dim + (head_dim - kRopeDim) + 2 * (i % 32), c, forward ? s : -s);
    });
}

struct RawWindowCache {
    sycl::half* ring_f16 = nullptr;
    size_t vram_bytes = 0;

    void init(sycl::queue& q) {
        detail::ordered(q);
        detail::require(!ring_f16 && !vram_bytes, "DSV41 window already allocated");
        ring_f16 = sycl::malloc_device<sycl::half>(kSwa * kHeadDim, q);
        if (!ring_f16) throw std::bad_alloc();
        vram_bytes = kSwa * kHeadDim * sizeof(sycl::half);
        try { reset(q); } catch (...) { free(q); throw; }
    }
    void free(sycl::queue& q) noexcept {
        if (!q.is_in_order() || !ring_f16) return;
        try {
            q.wait();
            sycl::free(ring_f16, q);
            ring_f16 = nullptr;
            vram_bytes = 0;
        } catch (...) {}
    }
    void reset(sycl::queue& q) {
        detail::ordered(q);
        detail::require(ring_f16 && vram_bytes == kSwa * kHeadDim * sizeof(sycl::half),
                        "DSV41 uninitialized window");
        q.memset(ring_f16, 0, vram_bytes);
    }
};

struct CompressedSourceCache {
    int ratio = 0;
    int max_rows = 0;
    sycl::half* rows_f16 = nullptr;
    float* pending_kv = nullptr;
    float* pending_gate = nullptr;
    size_t vram_bytes = 0;
    // Wave-31 (--kv fp4): the rows as one exact-890 slab; rows_f16 stays null. The pending pair stays FP32.
    bool is_fp4 = false;
    uint8_t* fp4_slab = nullptr;
    dsv41_kv_fp4::Fp4SlabLayout fp4_layout{0};

    static size_t row_store_bytes(int max_rows, bool fp4) {
        return fp4 ? dsv41_kv_fp4::Fp4SlabLayout(size_t(max_rows)).total_bytes
                   : detail::product(max_rows, kCompRowHalfs) * sizeof(sycl::half);
    }
    CompRowsOut out() const { return is_fp4 ? CompRowsOut(fp4_slab, max_rows) : CompRowsOut(rows_f16); }
    CompRows view() const { return is_fp4 ? CompRows(fp4_slab, max_rows) : CompRows(rows_f16); }
    // fn(address, bytes) for each contiguous piece of rows [first, first + n): one of FP16 rows, one per plane of an FP4 slab.
    template<class Fn>
    void row_spans(size_t first, size_t n, Fn&& fn) const {
        namespace kf = dsv41_kv_fp4;
        detail::require(first <= size_t(max_rows) && n <= size_t(max_rows) - first, "DSV41 cache rows out of range");
        if (!is_fp4) {
            fn(static_cast<void*>(rows_f16 + first * kCompRowHalfs), n * kCompRowHalfs * sizeof(sycl::half));
            return;
        }
        fn(static_cast<void*>(kf::comp_data(fp4_slab, fp4_layout, first)), n * kf::kCompDataBytes);
        fn(static_cast<void*>(kf::comp_scales(fp4_slab, fp4_layout, first)), n * kf::kCompScaleBytes);
        fn(static_cast<void*>(kf::idx_data(fp4_slab, fp4_layout, first)), n * kf::kIdxDataBytes);
        fn(static_cast<void*>(kf::idx_scales(fp4_slab, fp4_layout, first)), n * kf::kIdxScaleBytes);
    }
    // Zeroes the rows from live_rows on. Returns the bytes cleared.
    size_t clear_rows_from(sycl::queue& q, size_t live_rows) const {
        size_t cleared = 0;
        row_spans(live_rows, size_t(max_rows) - std::min(live_rows, size_t(max_rows)), [&](void* p, size_t bytes) {
            if (bytes) q.memset(p, 0, bytes);
            cleared += bytes;
        });
        return cleared;
    }

    void init(sycl::queue& q, int ratio_in, int max_ctx, bool fp4 = false) {
        detail::ordered(q);
        detail::require(!rows_f16 && !fp4_slab && !pending_kv && !pending_gate && !vram_bytes &&
                        (ratio_in == 1 || ratio_in == 2) && max_ctx > 0, "DSV41 invalid cache init");
#ifdef B70_XE_LPG
        detail::require(!fp4, "DSV41 FP4 KV needs an Xe2 card");
#endif
        ratio = ratio_in;
        max_rows = detail::ceil_div(max_ctx, ratio);
        is_fp4 = fp4;
        vram_bytes = row_store_bytes(max_rows, fp4);
        try {
            if (fp4) {
                fp4_layout = dsv41_kv_fp4::Fp4SlabLayout(size_t(max_rows));
                fp4_slab = sycl::aligned_alloc_device<uint8_t>(256, vram_bytes, q);
                if (!fp4_slab) throw std::bad_alloc();
            } else {
                rows_f16 = sycl::malloc_device<sycl::half>(vram_bytes / sizeof(sycl::half), q);
                if (!rows_f16) throw std::bad_alloc();
            }
            if (ratio == 2) {
                pending_kv = sycl::malloc_device<float>(2 * kHeadDim, q);
                if (!pending_kv) throw std::bad_alloc();
                pending_gate = pending_kv + kHeadDim;
                vram_bytes += 2 * kHeadDim * sizeof(float);
            }
            reset(q);
        } catch (...) { free(q); throw; }
    }
    void free(sycl::queue& q) noexcept {
        if (!q.is_in_order()) return;
        try {
            if (rows_f16 || fp4_slab || pending_kv) q.wait();
            if (rows_f16) sycl::free(rows_f16, q);
            rows_f16 = nullptr;
            if (fp4_slab) sycl::free(fp4_slab, q);
            fp4_slab = nullptr;
            fp4_layout = dsv41_kv_fp4::Fp4SlabLayout(0);
            is_fp4 = false;
            if (pending_kv) sycl::free(pending_kv, q);
            pending_kv = pending_gate = nullptr;
            max_rows = ratio = 0;
            vram_bytes = 0;
        } catch (...) {}
    }
    void reset(sycl::queue& q) {
        detail::ordered(q);
        detail::require((ratio == 1 || ratio == 2) && max_rows > 0, "DSV41 invalid cache");
        const size_t pending = ratio == 2 ? kHeadDim : 0;
        detail::check_buffers({detail::comp_span(view(), size_t(max_rows)), {pending_kv, pending}, {pending_gate, pending}});
        if (is_fp4) q.memset(fp4_slab, 0, fp4_layout.total_bytes);
        else q.memset(rows_f16, 0, size_t(max_rows) * kCompRowHalfs * sizeof(sycl::half));
        if (pending) {
            q.memset(pending_kv, 0, pending * sizeof(float));
            q.memset(pending_gate, 0, pending * sizeof(float));
        }
    }
};

#ifndef B70_XE_LPG
namespace detail {
// Rows [first, first + n) of a slab from FP32 latents [n, 512] and index keys [n, 128], rounded to FP16 before they are
// quantized: the same codes as quantizing the FP16 rows that the FP16 cache would hold.
struct QuantRowsFp4Kernel {
    const float *comp, *ik;
    uint8_t* slab;
    dsv41_kv_fp4::Fp4SlabLayout layout;
    size_t first;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const { return dsv41_kv_fp4::grf128(); }
    void operator()(sycl::item<1> it) const SYCL_ESIMD_KERNEL {
        namespace kf = dsv41_kv_fp4;
        const size_t i = it.get_id(0), row = first + i;
        kf::quant_comp_row_esimd(comp + i * kHeadDim, kf::comp_data(slab, layout, row), kf::comp_scales(slab, layout, row));
        kf::quant_idx_row_esimd(ik + i * kIdxDim, kf::idx_data(slab, layout, row),
                                reinterpret_cast<uint8_t*>(kf::idx_scales(slab, layout, row)));
    }
};
} // namespace detail
#endif
// The caller has checked that the rows lie inside the slab.
inline void quant_rows_fp4(sycl::queue& q, const float* comp, const float* ik, uint8_t* slab, int slab_rows, int first, int n) {
#ifdef B70_XE_LPG
    (void)q; (void)comp; (void)ik; (void)slab; (void)slab_rows; (void)first; (void)n;
    throw std::invalid_argument("DSV41 FP4 KV needs an Xe2 card");
#else
    q.parallel_for(sycl::range<1>(size_t(n)),
                   detail::QuantRowsFp4Kernel{comp, ik, slab, dsv41_kv_fp4::Fp4SlabLayout(size_t(slab_rows)), size_t(first)});
#endif
}

// Caller supplies consecutive chunks and retains the pending FP32 pair state
// across calls. Scratch needs num_rows * (512, 128, 1) elements respectively.
// The projection callback must enqueue on q and consume the unrotated latent.
template<class LaunchIdxKFn>
inline CommitRange commit_compressed_source(
    sycl::queue& q, CompressedSourceCache& cache, const float* state_kv_dev,
    const float* state_gate_dev, const float* comp_norm_w, const float* idx_k_norm_w,
    int pos0, int M, float rms_eps, float* scratch_comp_dev, float* scratch_ik_dev,
    int32_t* scratch_pos_dev, LaunchIdxKFn&& launch_idx_k) {
    detail::ordered(q);
    const int ratio = cache.ratio;
    const auto range = detail::completed(pos0, M, ratio);
    detail::require(detail::valid_eps(rms_eps) && detail::ceil_div(pos0 + M, ratio) <= cache.max_rows,
                    "DSV41 invalid commit range or epsilon");
    const size_t rows = range.num_rows, n = size_t(M) * kHeadDim;
    auto* dst = cache.rows_f16;
    auto* pending_kv = cache.pending_kv;
    auto* pending_gate = cache.pending_gate;
    const size_t pending = ratio == 2 ? kHeadDim : 0;
    detail::check_buffers({detail::comp_span(cache.view(), size_t(cache.max_rows)),
                           {pending_kv, pending}, {pending_gate, pending},
                           {scratch_comp_dev, rows * kHeadDim}, {scratch_ik_dev, rows * kIdxDim},
                           {scratch_pos_dev, rows}},
                          {{state_kv_dev, n}, {state_gate_dev, ratio == 2 || state_gate_dev ? n : 0},
                           {comp_norm_w, kHeadDim}, {idx_k_norm_w, kIdxDim}});
    if (rows) {
        detail::elements(q, rows * kHeadDim, [=](size_t i) {
            const int block = i / kHeadDim, d = i % kHeadDim;
            const int pos = (range.first_row + block) * ratio;
            if (!d) scratch_pos_dev[block] = pos;
            if (ratio == 1) {
                scratch_comp_dev[i] = state_kv_dev[i];
            } else {
                const size_t odd = size_t(pos + 1 - pos0) * kHeadDim + d;
                const float a = pos < pos0 ? pending_kv[d] : state_kv_dev[odd - kHeadDim];
                const float ga = pos < pos0 ? pending_gate[d] : state_gate_dev[odd - kHeadDim];
                scratch_comp_dev[i] = detail::pool_pair(a, state_kv_dev[odd], ga, state_gate_dev[odd]);
            }
        });
        rms_norm_f32(q, scratch_comp_dev, comp_norm_w, scratch_comp_dev, range.num_rows, kHeadDim, rms_eps);
        launch_idx_k(static_cast<const float*>(scratch_comp_dev), scratch_ik_dev, range.num_rows);
        rms_norm_f32(q, scratch_ik_dev, idx_k_norm_w, scratch_ik_dev, range.num_rows, kIdxDim, rms_eps);
        rope_last64_inplace_f32(q, scratch_comp_dev, 0, scratch_pos_dev, range.num_rows, 1, kHeadDim, ratio, true);
        rope_last64_inplace_f32(q, scratch_ik_dev, 0, scratch_pos_dev, range.num_rows, 1, kIdxDim, ratio, true);
        if (cache.is_fp4)
            quant_rows_fp4(q, scratch_comp_dev, scratch_ik_dev, cache.fp4_slab, cache.max_rows, range.first_row, range.num_rows);
        else detail::elements(q, rows * kCompRowHalfs, [=](size_t i) {
            const size_t row = i / kCompRowHalfs, d = i % kCompRowHalfs;
            const float v = d < kHeadDim ? scratch_comp_dev[row * kHeadDim + d]
                                         : scratch_ik_dev[row * kIdxDim + (d - kHeadDim)];
            dst[size_t(range.first_row) * kCompRowHalfs + i] = sycl::half(v);
        });
    }
    // A chunk can both consume and replace pending state. Write it only after
    // all readers have finished, including when the chunk completes no row.
    if (ratio == 2 && (pos0 + M) % 2) {
        q.memcpy(pending_kv, state_kv_dev + n - kHeadDim, kHeadDim * sizeof(float));
        q.memcpy(pending_gate, state_gate_dev + n - kHeadDim, kHeadDim * sizeof(float));
    }
    return range;
}

inline void select_lightning_topk(
    sycl::queue& q, const CompRows& comp_rows, const float* iq_rot_dev,
    const float* iw_scaled_dev, int pos0, int M, int ratio, bool pick_cand_blocks,
    const int32_t* cand_blocks_in, int k_blk_in, int32_t* cand_blocks_out, int& k_blk_out,
    int32_t* topk_sorted_out, int& k_sel_out, float* scratch_scores_dev, size_t scratch_floats_cap,
    int32_t* scratch_idx_dev, size_t scratch_idx_cap, int top_k_rows = kTopK,
    int cand_block_size = kCandBlockSize, int cand_topk_blocks = kCandTopKBlocks,
    bool fast_topk = false, bool dpas_scorer = false, unsigned stages = 7u, bool dpas_batch = false,
    bool merge_wide = true, bool fast_merge = false, bool restricted_fast = false) {
    // fast_merge (Wave-30E): select the winning rows and insert the new blocks instead of sorting 4096 keys per tile.
    // restricted_fast (Wave-30E): with dpas_batch, score candidate lists over contiguous rows under a block bitmap.
    // Both give equal outputs; the scratch buffers differ.
    // merge_wide (Wave-28Y): 512 or 1024 merge lanes when at most 64 merge groups run; equal bits.
    // dpas_batch (Wave-28X): with dpas_scorer, batches of 96 and more queries on unrestricted rows; equal bits.
    // dpas_scorer (Wave-20Y, opt-in, lossy order): Xe2 XMX scorer; falls back on Xe-LPG.
    // stages: profiling mask (1 dedup, 2 score, 4 merge); results are only valid at 7.
#ifdef B70_XE_LPG
    (void)dpas_scorer;
    (void)dpas_batch;
    (void)fast_merge;
    (void)restricted_fast;
#endif
    detail::ordered(q);
    const int end = detail::end_pos(pos0, M), bs = cand_block_size;
    const auto layout = detail::layout(top_k_rows, cand_topk_blocks);
    const size_t need = select_scratch_floats(M, end, ratio, top_k_rows, cand_topk_blocks);
    const int n_comp = end / ratio;
    detail::require(&k_blk_out != &k_sel_out && bs > 0 && bs <= detail::kTile,
                    "DSV41 invalid Lightning block size or output lengths");
    k_blk_out = k_sel_out = 0;
    if (!n_comp) return;
    const int blocks = detail::ceil_div(n_comp, bs);
    const int kb = pick_cand_blocks ? std::min(blocks, cand_topk_blocks) : 0;
    const int kr = std::min(n_comp, top_k_rows);
    const bool restricted = cand_blocks_in != nullptr;
    detail::require((restricted ? !pick_cand_blocks && k_blk_in > 0 && k_blk_in <= cand_topk_blocks
                                : k_blk_in == 0) &&
                    scratch_floats_cap >= need && scratch_idx_cap >= need,
                    "DSV41 invalid candidate list or insufficient selection scratch");
    detail::check_buffers({{scratch_scores_dev, need}, {scratch_idx_dev, need},
                           {cand_blocks_out, size_t(M) * kb}, {topk_sorted_out, size_t(M) * kr}},
                          {detail::comp_span(comp_rows, size_t(n_comp)),
                           {iq_rot_dev, size_t(M) * kIdxHeads * kIdxDim},
                           {iw_scaled_dev, size_t(M) * kIdxHeads}, {cand_blocks_in, size_t(M) * k_blk_in}});
    k_blk_out = kb;
    k_sel_out = kr;
    const int tile = detail::kTile / bs * bs;
    const int stride = layout.stride();
    const bool fp4 = comp_rows.is_fp4();
#ifndef B70_XE_LPG
    const auto comp_addr = fp4 ? reinterpret_cast<uintptr_t>(comp_rows.fp4) : reinterpret_cast<uintptr_t>(comp_rows.f16);
    const bool aligned16 = (((comp_addr | reinterpret_cast<uintptr_t>(iq_rot_dev) |
                              reinterpret_cast<uintptr_t>(scratch_scores_dev) |
                              reinterpret_cast<uintptr_t>(scratch_idx_dev)) & 15u) == 0u) && ((stride & 3) == 0);
    bool can_batch = dpas_scorer && aligned16 && dpas_batch && n_comp <= (1 << 24) &&
                     comp_addr % 64 == 0 && (!fp4 || tile % 16 == 0);
    if (can_batch) {
        using B = detail::TopkDpasBatchScorer<8, 4>;
        const auto dev = q.get_device();
        can_batch = dev.get_info<sycl::info::device::local_mem_size>() >= B::kSlm &&
                    dev.get_info<sycl::info::device::max_work_group_size>() >= B::kThreads;
    }
    // The bitmap takes the place of the private block list. Every batch of the call has to be wide enough.
    const int tail = M % detail::kQueries;
    const bool select_rows = fast_merge && top_k_rows == kTopK;
    // It walks all n_comp rows, so above the list's own length it adds tiles; only the fast merge is cheap enough for them.
    const int max_rows = select_rows ? detail::kTopkMaskedMaxRows : std::min(detail::kTopkMaskedMaxRows, k_blk_in * bs);
    const bool fast_row_merge = select_rows && (!kb || tile / bs <= detail::kPoolNew);
    const bool masked = restricted && restricted_fast && can_batch && bs == 8 && n_comp <= max_rows &&
                        8 * detail::ceil_div(detail::ceil_div(blocks, 32), 8) <= cand_topk_blocks &&
                        M >= detail::kTopkBatchMin && (tail == 0 || tail >= detail::kTopkBatchMin);
#else
    constexpr bool masked = false;
#endif
    const int total = restricted && !masked ? k_blk_in * bs : n_comp;
    const size_t merge_wg = merge_wide && (stages & 4u)
                                ? q.get_device().get_info<sycl::info::device::max_work_group_size>() : 0;
    for (int first = 0; first < M;) {
        const int batch = std::min(M - first, detail::kQueries);
        if (masked && (stages & 1u)) {
            // One bit per block: duplicates and out-of-range IDs need no sort.
            const int words = detail::ceil_div(blocks, 32);
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<uint32_t, 1> set(words, h);
                h.parallel_for(sycl::nd_range<1>{size_t(batch) * 256, 256}, detail::Kernel{[=](sycl::nd_item<1> it) {
                    const int t = it.get_group(0), lane = it.get_local_linear_id();
                    const auto* src = cand_blocks_in + size_t(t + first) * k_blk_in;
                    auto* dst = scratch_idx_dev + size_t(t) * stride + layout.block_offset();
                    for (int i = lane; i < words; i += 256) set[i] = 0u;
                    it.barrier(sycl::access::fence_space::global_and_local);
                    for (int i = lane; i < k_blk_in; i += 256) {
                        const int id = src[i];
                        if (id < 0 || id >= blocks) continue;
                        sycl::atomic_ref<uint32_t, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                                         sycl::access::address_space::local_space>(set[id / 32]) |= 1u << (id % 32);
                    }
                    it.barrier(sycl::access::fence_space::global_and_local);
                    // The scorer reads whole tiles of eight words.
                    for (int i = lane; i < (words + 7) / 8 * 8; i += 256) dst[i] = i < words ? int32_t(set[i]) : 0;
                }});
            });
        } else if (restricted && (stages & 1u)) {
            // Sort a private copy of each candidate list in SLM. Drop duplicate
            // and invalid IDs before any dot products, even across tile boundaries.
            const int cap = detail::sort_size(k_blk_in);
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<uint32_t, 1> ids(cap, h);
                h.parallel_for(sycl::nd_range<1>{size_t(batch) * 256, 256}, detail::Kernel{[=](sycl::nd_item<1> it) {
                    const int t = it.get_group(0), lane = it.get_local_linear_id();
                    const auto* src = cand_blocks_in + size_t(t + first) * k_blk_in;
                    auto* dst = scratch_idx_dev + t * stride + layout.block_offset();
                    detail::unique_blocks(src, dst, k_blk_in, blocks, ids, lane, 256,
                                          [&]() { it.barrier(sycl::access::fence_space::local_space); });
                }});
            });
        }
        for (int base = 0; base < total;) {
            const int count = std::min(total - base, tile);
            const bool last = base + count == total;
            const int tile_blocks = detail::ceil_div(count, bs);
#ifndef B70_XE_LPG
            const bool use_dpas = dpas_scorer && aligned16 && (stages & 2u);
            // Card-4 cold ABBA: 1.4-1.96x over TopkDpasScorer at 96..512 queries.
            const bool use_batch = use_dpas && can_batch && !restricted && batch >= detail::kTopkBatchMin;
            const auto score_dpas = [&]<bool FP4>() {
                const auto keys = detail::idx_src<FP4>(comp_rows);
                if (masked) {
                    detail::submit_topk_batch<8, 4, true, FP4>(q, keys, iq_rot_dev, iw_scaled_dev, scratch_scores_dev,
                                                               scratch_idx_dev, pos0, first, ratio, n_comp, base, count, stride,
                                                               batch, detail::topk_batch_wgs(batch), layout.block_offset());
                } else if (use_batch) {
                    detail::submit_topk_batch<8, 4, false, FP4>(q, keys, iq_rot_dev, iw_scaled_dev, scratch_scores_dev,
                                                                scratch_idx_dev, pos0, first, ratio, n_comp, base, count, stride,
                                                                batch, detail::topk_batch_wgs(batch));
                } else {
                    using Scorer = detail::TopkDpasScorer<true, FP4>;
                    const int span = Scorer::kThreads * Scorer::kRows;
                    const int iters = batch >= 32 ? 4 : 1;
                    const int wgs = detail::ceil_div(count, span * iters);
                    q.parallel_for(sycl::nd_range<1>{size_t(batch) * wgs * Scorer::kThreads, size_t(Scorer::kThreads)},
                                   Scorer{keys, iq_rot_dev, iw_scaled_dev,
                                          scratch_scores_dev, scratch_idx_dev, pos0, first, ratio, n_comp, base, count,
                                          bs, stride, layout.block_offset(), wgs, iters, restricted});
                }
            };
            if (use_dpas) {   // masked implies it
                if (fp4) score_dpas.template operator()<true>();
                else score_dpas.template operator()<false>();
            } else
#endif
            if (stages & 2u) {
            const auto score_simt = [&]<bool FP4>() {
            const auto comp_keys = detail::idx_src<FP4>(comp_rows);
            if (!fast_topk) {
                // One SG16 per row. Each lane has eight terms per head and the
                // same fixed tree. ReLU precedes multiplication by the signed iw.
                q.parallel_for(sycl::nd_range<1>{size_t(batch) * count * 16, 16}, detail::Kernel{[=](sycl::nd_item<1> it) {
                    const int t = it.get_group(0) / count, i = it.get_group(0) % count;
                    const int lane = it.get_local_linear_id(), m = first + t;
                    const int off = t * stride;
                    const auto* list = restricted ? scratch_idx_dev + off + layout.block_offset() : nullptr;
                    const int row = detail::candidate_row(list, base + i, bs, n_comp);
                    float score = detail::neg_inf;
                    if (row < (pos0 + m + 1) / ratio) {
                        const auto k = detail::idx_row(comp_keys, size_t(row));
                        const auto* iq = iq_rot_dev + size_t(m) * kIdxHeads * kIdxDim;
                        score = 0;
#pragma unroll 1
                        for (int h = 0; h < kIdxHeads; ++h) {
                            float dot = 0;
#pragma unroll
                            for (int d = 0; d < kIdxDim; d += 16)
                                dot += iq[h * kIdxDim + d + lane] * float(k[d + lane]);
                            dot = detail::sum16(it.get_sub_group(), dot);
                            score += sycl::fmax(dot, 0.0f) * iw_scaled_dev[size_t(m) * kIdxHeads + h];
                        }
                    }
                    if (!lane) {
                        scratch_scores_dev[off + i] = score;
                        scratch_idx_dev[off + i] = row;
                    }
                }});
            } else {
                // Share one query across 16 SG16s. Keep four keys per subgroup
                // in registers across heads, retaining the scalar reduction order.
                constexpr int per_sg = 4, tile_rows = 16 * per_sg, query_size = kIdxHeads * kIdxDim;
                const int tiles = detail::ceil_div(count, tile_rows);
                q.submit([&](sycl::handler& h) {
                    detail::LocalFloats iq_slm(query_size + kIdxHeads, h);
                    h.parallel_for(sycl::nd_range<1>{size_t(batch) * tiles * 256u, 256u},
                                   detail::Kernel{[=](sycl::nd_item<1> it) {
                        const int t = it.get_group(0) / tiles, m = first + t, off = t * stride;
                        const int lid = it.get_local_linear_id();
                        const auto sg = it.get_sub_group();
                        const int lane = sg.get_local_linear_id();
                        const int i0 = (it.get_group(0) % tiles) * tile_rows + sg.get_group_linear_id();
                        const auto* iq = iq_rot_dev + size_t(m) * query_size;
                        for (int j = lid; j < query_size; j += 256) iq_slm[j] = iq[j];
                        if (lid < kIdxHeads) iq_slm[query_size + lid] = iw_scaled_dev[size_t(m) * kIdxHeads + lid];
                        it.barrier(sycl::access::fence_space::local_space);

                        const auto* list = restricted ? scratch_idx_dev + off + layout.block_offset() : nullptr;
                        int row[per_sg];
                        bool live[per_sg];
                        float score[per_sg], kv[per_sg][8] = {};
#pragma unroll
                        for (int k = 0; k < per_sg; ++k) {
                            const int i = i0 + k * 16;
                            row[k] = i < count ? detail::candidate_row(list, base + i, bs, n_comp) : 0;
                            live[k] = i < count && row[k] < (pos0 + m + 1) / ratio;
                            score[k] = live[k] ? 0.0f : detail::neg_inf;
                            if (live[k]) {
                                const auto key = detail::idx_row(comp_keys, size_t(row[k]));
#pragma unroll
                                for (int j = 0; j < 8; ++j) kv[k][j] = float(key[j * 16 + lane]);
                            }
                        }
#pragma unroll 1
                        for (int head = 0; head < kIdxHeads; ++head) {
                            float qv[8];
#pragma unroll
                            for (int j = 0; j < 8; ++j) qv[j] = iq_slm[head * kIdxDim + j * 16 + lane];
                            const float iw = iq_slm[query_size + head];
#pragma unroll
                            for (int k = 0; k < per_sg; ++k) {
                                float dot = 0;
#pragma unroll
                                for (int j = 0; j < 8; ++j) dot += qv[j] * kv[k][j];
                                dot = detail::sum16(sg, dot);
                                if (live[k]) score[k] += sycl::fmax(dot, 0.0f) * iw;
                            }
                        }
                        if (!lane) {
#pragma unroll
                            for (int k = 0; k < per_sg; ++k) {
                                const int i = i0 + k * 16;
                                if (i < count) {
                                    scratch_scores_dev[off + i] = score[k];
                                    scratch_idx_dev[off + i] = row[k];
                                }
                            }
                        }
                    }});
                });
            }
            };
            if (fp4) score_simt.template operator()<true>();
            else score_simt.template operator()<false>();
            }

            // Row and block reductions read the same untouched tile, with
            // separate carry regions. At most 4096 uint64_t keys (32 KiB SLM).
            const int cap = detail::sort_size(std::max(count + kr, kb ? tile_blocks + kb : 0));
#ifndef B70_XE_LPG
            if (fast_row_merge && (stages & 4u)) {
                using Select = detail::TopkSelectKernel<8>;
                q.parallel_for(sycl::nd_range<1>{size_t(batch) * 8, 8},
                               Select{scratch_scores_dev, scratch_idx_dev,
                                      last ? topk_sorted_out + size_t(first) * kr : nullptr, count, kr, n_comp, stride,
                                      base != 0});
                if (kb)
                    detail::submit_topk_pool(q, scratch_scores_dev, scratch_idx_dev, last ? cand_blocks_out : nullptr,
                                             detail::Merge{layout.block_offset(), tile_blocks, kb, blocks, base, bs, 0,
                                                           true, count},
                                             pos0, first, ratio, stride, batch);
                base += count;
                continue;
            }
#endif
            if (stages & 4u) q.submit([&](sycl::handler& h) {
                sycl::local_accessor<uint64_t, 1> keys(cap, h);
                const size_t groups = size_t(batch) * (kb ? 2 : 1);
                const size_t lanes = groups <= detail::kTopkMergeWideGroups && merge_wg >= 512
                                         ? detail::topk_merge_lanes(cap, merge_wg) : 256;
                h.parallel_for(sycl::nd_range<1>{groups * lanes, lanes}, detail::Kernel{[=](sycl::nd_item<1> it) {
                    const int group = it.get_group(0), t = group % batch;
                    const bool pool = group >= batch;
                    const int m = t + first;
                    const detail::Merge op{pool ? layout.block_offset() : detail::kTile,
                                           pool ? tile_blocks : count, pool ? kb : kr,
                                           pool ? blocks : n_comp, base, bs, (pos0 + m + 1) / ratio, pool, count};
                    int32_t* dst = nullptr;
                    if (last) dst = pool ? cand_blocks_out + size_t(m) * kb : topk_sorted_out + size_t(m) * kr;
                    op.run(scratch_scores_dev + t * stride, scratch_idx_dev + t * stride, dst,
                           keys, it.get_local_linear_id(), it.get_local_range(0),
                           [&](bool global = false) {
                               it.barrier(global ? sycl::access::fence_space::global_and_local
                                                 : sycl::access::fence_space::local_space);
                           });
                }});
            });
            base += count;
        }
        first += batch;
    }
}

// Stage the tail before writing any ring slot, including for chunks >128.
// Scratch capacity: (128 + M) * 512 halves. One work-group per query head.
// The sink has a logit but no value, so it participates only in max and sum.
inline void attend_and_update_window(
    sycl::queue& q, RawWindowCache& raw_cache, const float* q_rot_dev, const float* kv_rot_dev,
    const float* attn_sinks_dev, const CompRows& comp_rows, const int32_t* topk_sorted_dev,
    int k_sel, int pos0, int M, int ratio, sycl::half* scratch_win_f16, float* attn_derope_out_dev,
    bool fast_rope = true, bool fuse_derope = true) {
    detail::ordered(q);
    const int end = detail::end_pos(pos0, M);
    detail::require(ratio >= 0 && ratio <= 2 && k_sel >= 0 && k_sel <= kTopK,
                    "DSV41 invalid attention arguments");
    const int selected = ratio ? k_sel : 0;
    const int n_comp = selected ? end / ratio : 0;
    const size_t n = size_t(M) * kHeads * kHeadDim;
    auto* ring = raw_cache.ring_f16;
    detail::check_buffers({{ring, kSwa * kHeadDim}, {scratch_win_f16, (size_t(M) + kSwa) * kHeadDim},
                           {attn_derope_out_dev, n}},
                          {{q_rot_dev, n}, {kv_rot_dev, size_t(M) * kHeadDim}, {attn_sinks_dev, kHeads},
                           detail::comp_span(comp_rows, size_t(n_comp)),
                           {topk_sorted_dev, size_t(M) * selected}});
    const int prev = std::min(pos0, kSwa - 1);
    detail::elements(q, (size_t(prev) + M) * kHeadDim, [=](size_t i) {
        const int t = i / kHeadDim;
        if (t < prev) {
            const int slot = (pos0 - prev + t) % kSwa;
            scratch_win_f16[i] = ring[slot * kHeadDim + i % kHeadDim];
        } else {
            scratch_win_f16[i] = sycl::half(kv_rot_dev[i - prev * kHeadDim]);
        }
    });
    const float scale = 1.0f / std::sqrt(float(kHeadDim));
    // Fuse only for M <= 5 (spec=0 M=1 and DSpark M=2..5 win +0.1..+1.4% 0-ULP; M=8 regressed 0.9498x).
    const bool fused_derope = fuse_derope && M <= 5;
    auto submit_strict = [&]<bool Fused, bool FP4>() {
        const auto comp = detail::comp_src<FP4>(comp_rows);
        [[maybe_unused]] const auto rope = detail::resolve_rope(Fused ? ratio : 0);
        q.submit([&](sycl::handler& h) {
            detail::LocalFloats logits(kSwa + selected, h), partial(16, h);
            sycl::local_accessor<int32_t, 1> rows(std::max(1, selected), h);
            h.parallel_for(sycl::nd_range<1>{size_t(M) * kHeads * 256, 256}, detail::Kernel{[=](sycl::nd_item<1> it) {
                const size_t head = it.get_group(0);
                const int m = head / kHeads, lane = it.get_local_linear_id();
                const auto sg = it.get_sub_group();
                const int pos = pos0 + m, visible = ratio ? (pos + 1) / ratio : 0;
                const int len = sycl::min(kSwa, pos + 1), count = len + selected;
                const auto* raw = scratch_win_f16 + size_t(prev + m + 1 - len) * kHeadDim;
                const float* query = q_rot_dev + head * kHeadDim;
                const float sink = attn_sinks_dev[head % kHeads];
                for (int j = lane; j < selected; j += 256) {
                    const int id = topk_sorted_dev[size_t(m) * selected + j];
                    rows[j] = id >= 0 && id < visible ? id : -1;
                }
                it.barrier(sycl::access::fence_space::local_space);
                const auto value = [&](int j) -> detail::ValueRow<FP4> {
                    if (j < len) return raw + j * kHeadDim;
                    const int id = rows[j - len];
                    if (id < 0) return nullptr;
                    return detail::comp_row(comp, size_t(id));
                };
                // One subgroup computes each dot. Do not touch a masked cache row.
                float mx = sink;
                for (int j = sg.get_group_linear_id(); j < count; j += 16) {
                    const auto v = value(j);
                    float score = detail::neg_inf;
                    if (v) {
                        float dot = 0;
#pragma unroll 4
                        for (int d = sg.get_local_linear_id(); d < kHeadDim; d += 16)
                            dot += query[d] * float(v[d]);
                        score = detail::sum16(sg, dot) * scale;
                    }
                    if (sg.get_local_linear_id() == 0) logits[j] = score;
                    mx = sycl::fmax(mx, score);
                }
                mx = sycl::reduce_over_group(it.get_group(), mx, sycl::maximum<float>());
                it.barrier(sycl::access::fence_space::local_space);
                float sum = 0;
                for (int j = lane; j < count; j += 256) {
                    const float weight = sycl::exp(logits[j] - mx);
                    logits[j] = weight;
                    sum += weight;
                }
                const float inv = 1.0f / (detail::sum256(it, partial, sum) + sycl::exp(sink - mx));
                float lo = 0, hi = 0;
                for (int j = 0; j < count; ++j) {
                    const auto v = value(j);
                    if (v) {
                        lo += logits[j] * float(v[lane]);
                        hi += logits[j] * float(v[lane + 256]);
                    }
                }
                const float lo_norm = lo * inv;
                const float hi_norm = hi * inv;
                attn_derope_out_dev[head * kHeadDim + lane] = lo_norm;
                float high = hi_norm;
                if constexpr (Fused) {
                    // Converged collective: every lane in every subgroup participates,
                    // including lanes whose high half is outside the rotated suffix.
                    const float mate_hi_norm = sycl::permute_group_by_xor(sg, hi_norm, 1u);
                    if (lane >= 192) {
                        const int pair = (lane - 192) / 2;
                        const float theta = rope.angle(pos, pair);
                        const float c = sycl::cos(theta) * rope.magnitude;
                        const float s = -sycl::sin(theta) * rope.magnitude;
                        high = (lane & 1) ? mate_hi_norm * s + hi_norm * c
                                          : hi_norm * c - mate_hi_norm * s;
                    }
                }
                attn_derope_out_dev[head * kHeadDim + lane + 256] = high;
            }});
        });
    };
    const auto submit = [&]<bool FP4>() {
        if (fused_derope) submit_strict.template operator()<true, FP4>();
        else              submit_strict.template operator()<false, FP4>();
    };
    if (comp_rows.is_fp4()) submit.template operator()<true>();
    else submit.template operator()<false>();
    if (!fused_derope)
        rope_last64_inplace_f32(q, attn_derope_out_dev, pos0, nullptr, M, kHeads, kHeadDim, ratio, false, fast_rope);
    const int retained = std::min(M, kSwa);
    detail::elements(q, size_t(retained) * kHeadDim, [=](size_t i) {
        const int m = M - retained + int(i / kHeadDim);
        ring[((pos0 + m) % kSwa) * kHeadDim + i % kHeadDim] =
            scratch_win_f16[size_t(prev + m) * kHeadDim + i % kHeadDim];
    });
}

inline void extract_wo_a_group_in(sycl::queue& q, const float* attn_32768, float* grp_4096, int M, int g) {
    detail::ordered(q);
    detail::require(M > 0 && g >= 0 && g < kOGroups, "DSV41 invalid wo_a input group");
    constexpr int width = kHeads * kHeadDim / kOGroups;
    const size_t n = size_t(M) * width;
    detail::check_buffers({{grp_4096, n}}, {{attn_32768, n * kOGroups}});
    detail::elements(q, n, [=](size_t i) {
        grp_4096[i] = attn_32768[(i / width * kOGroups + g) * width + i % width];
    });
}

inline void insert_wo_a_group_out(sycl::queue& q, const float* grp_1024, float* cat_8192, int M, int g) {
    detail::ordered(q);
    detail::require(M > 0 && g >= 0 && g < kOGroups, "DSV41 invalid wo_a output group");
    const size_t n = size_t(M) * kOLora;
    detail::check_buffers({{cat_8192, n * kOGroups}}, {{grp_1024, n}});
    detail::elements(q, n, [=](size_t i) {
        cat_8192[(i / kOLora * kOGroups + g) * kOLora + i % kOLora] = grp_1024[i];
    });
}
#endif // B70_SHARED_HOST_ONLY

} // namespace b70::dsv41_attn
