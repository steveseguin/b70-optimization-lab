#pragma once
// models/ptq10_ops.hpp — Prism PTQ1_0 dense-trit projection, latent-row lookup,
// normalized blockwise Sylvester FWHT, and GDN V-head feature regrouping.
// Codec and transform semantics: PrismML-Eng/llama.cpp PR #29077.

#include "gguf.hpp"
#include "platform.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace b70::ptq10 {

inline void require_in_order(const sycl::queue& q) {
    if (!q.is_in_order()) throw std::invalid_argument("PTQ1_0 kernels require an in-order SYCL queue");
}

inline size_t checked_elems(int a, int b, const char* what) {
    if (a <= 0 || b <= 0) throw std::invalid_argument(std::string("invalid ") + what);
    const size_t ua = static_cast<size_t>(a), ub = static_cast<size_t>(b);
    if (ua > std::numeric_limits<size_t>::max() / ub)
        throw std::overflow_error(std::string(what) + " element count overflow");
    return ua * ub;
}

struct TritPosition {
    int byte, digit;
};

constexpr TritPosition trit_position(int j) {
    if (j < 80) return {j % 16, j / 16};
    if (j < 120) return {16 + (j - 80) % 8, (j - 80) / 8};
    return {24 + (j - 120) % 2, (j - 120) / 2};
}

inline int trit_at(const uint8_t* blk, int j) {
    const auto [byte, n] = trit_position(j);
    const int p = n == 0 ? 1 : (n == 1 ? 3 : (n == 2 ? 9 : (n == 3 ? 27 : 81)));
    const uint8_t q = static_cast<uint8_t>(blk[byte] * p);
    return static_cast<int>((static_cast<uint16_t>(q) * 3) >> 8) - 1;
}

constexpr uint16_t pack_trit5(uint32_t value) {
    uint16_t packed = 0;
#pragma unroll
    for (int digit = 0; digit < 5; ++digit) {
        const uint32_t power = digit == 0 ? 1u : (digit == 1 ? 3u : (digit == 2 ? 9u : (digit == 3 ? 27u : 81u)));
        const uint32_t q = static_cast<uint8_t>(value * power);
        const uint16_t trit = static_cast<uint16_t>((q * 3u) >> 8);
        packed |= static_cast<uint16_t>(trit << (digit * 2));
    }
    return packed;
}

inline constexpr std::array<uint16_t, 256> trit5_lut = [] {
    std::array<uint16_t, 256> table{};
    for (uint32_t value = 0; value < 256; ++value) table[value] = pack_trit5(value);
    return table;
}();

inline bool is_prism_quant(uint32_t type) {
    return type == GGML_PTQ1_0 || type == GGML_PQ2_0;
}

inline sycl::nd_range<1> subgroup_range(size_t jobs) {
    if (jobs > std::numeric_limits<uint32_t>::max() ||
        jobs > std::numeric_limits<size_t>::max() / 16u)
        throw std::overflow_error("Prism work-group count overflow");
    return sycl::nd_range<1>(jobs * 16u, 16u);
}

template <bool DenseTrit>
inline int quant_at(const uint8_t* blk, int j) {
    if constexpr (DenseTrit) return trit_at(blk, j);
    return ((blk[2 + j / 4] >> (2 * (j % 4))) & 3) - 1;
}

template <bool DenseTrit>
inline float block_scale(const uint8_t* blk) {
    return f16_bits_to_f32(rd_u16(blk + (DenseTrit ? 26 : 0)));
}

template <bool DenseTrit>
struct PtqGemmKernel {
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* bias;
    int N, K, M;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t job = static_cast<size_t>(it.get_group(0));
        const size_t row = job / static_cast<size_t>(M);
        const size_t token = job % static_cast<size_t>(M);
        auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const uint8_t* wrow = W + row * static_cast<size_t>(K / 128) * (DenseTrit ? 28u : 34u);
        const float* xrow = X + token * static_cast<size_t>(K);
        float acc = 0.0f;
        const int blocks = K / 128;
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * (DenseTrit ? 28u : 34u);
            float partial = 0.0f;
            const size_t base = static_cast<size_t>(b) * 128u + static_cast<size_t>(lane) * 8u;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int j = lane * 8 + t;
                partial = mac(partial, static_cast<float>(quant_at<DenseTrit>(blk, j)), xrow[base + static_cast<size_t>(t)]);
            }
            acc = mac(acc, block_scale<DenseTrit>(blk), partial);
        }
        const float sum = sycl::reduce_over_group(sg, acc, sycl::plus<float>());
        if (lane == 0) {
            const size_t out = token * static_cast<size_t>(N) + row;
            float value = sum;
            if (bias) value += bias[row];
            if (add_to_y) value += Y[out];
            Y[out] = value;
        }
    }
};

struct Ptq1M1Kernel {
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* bias;
    int N, K;
    bool add_to_y;
    sycl::local_accessor<uint16_t, 1> lut;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        constexpr int rows = 4;
        const size_t first_row = static_cast<size_t>(it.get_group(0)) * rows;
        const size_t last_row = static_cast<size_t>(N - 1);
        auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        for (int i = lane; i < 256; i += 16) lut[i] = trit5_lut[i];
        sycl::group_barrier(it.get_group());
        const int blocks = K / 128;
        float acc[rows] = {};
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* blks[rows];
#pragma unroll
            for (int r = 0; r < rows; ++r) {
                const size_t row = sycl::min(first_row + static_cast<size_t>(r), last_row);
                blks[r] = W + (row * static_cast<size_t>(blocks) + static_cast<size_t>(b)) * 28u;
            }
            float partial[rows] = {};
            // Preserve the original subgroup dot-product order: each lane owns
            // eight consecutive features, including the four qh digits.
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int j = lane * 8 + t;
                const auto [byte, digit] = trit_position(j);
                const float x = X[static_cast<size_t>(b) * 128u + static_cast<size_t>(j)];
#pragma unroll
                for (int r = 0; r < rows; ++r) {
                    const int trit = ((lut[blks[r][byte]] >> (2 * digit)) & 3) - 1;
                    partial[r] = mac(partial[r], static_cast<float>(trit), x);
                }
            }
#pragma unroll
            for (int r = 0; r < rows; ++r)
                acc[r] = mac(acc[r], block_scale<true>(blks[r]), partial[r]);
        }
#pragma unroll
        for (int r = 0; r < rows; ++r) {
            const float sum = sycl::reduce_over_group(sg, acc[r], sycl::plus<float>());
            const size_t row = first_row + static_cast<size_t>(r);
            if (lane == 0 && row < static_cast<size_t>(N)) {
                float value = sum;
                if (bias) value += bias[row];
                if (add_to_y) value += Y[row];
                Y[row] = value;
            }
        }
    }
};

template <int Tokens>
struct Ptq1PrefillKernel {
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* bias;
    int N, K, M;
    bool add_to_y;
    size_t tiles;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t job = static_cast<size_t>(it.get_group(0));
        const size_t row = job / tiles;
        const size_t first_token = (job % tiles) * Tokens;
        auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int blocks = K / 128;
        const uint8_t* wrow = W + row * static_cast<size_t>(blocks) * 28u;
        float acc[Tokens] = {};
        for (int b = 0; b < blocks; ++b) {
            const uint8_t* blk = wrow + static_cast<size_t>(b) * 28u;
            float partial[Tokens] = {};
            const size_t base = static_cast<size_t>(b) * 128u + static_cast<size_t>(lane) * 8u;
#pragma unroll
            for (int t = 0; t < 8; ++t) {
                const int j = lane * 8 + t;
                const float weight = static_cast<float>(trit_at(blk, j));
#pragma unroll
                for (int token = 0; token < Tokens; ++token) {
                    if (first_token + static_cast<size_t>(token) < static_cast<size_t>(M))
                        partial[token] = mac(partial[token], weight,
                                             X[(first_token + static_cast<size_t>(token)) * static_cast<size_t>(K) + base + static_cast<size_t>(t)]);
                }
            }
#pragma unroll
            for (int token = 0; token < Tokens; ++token)
                acc[token] = mac(acc[token], block_scale<true>(blk), partial[token]);
        }
#pragma unroll
        for (int token = 0; token < Tokens; ++token) {
            const float sum = sycl::reduce_over_group(sg, acc[token], sycl::plus<float>());
            const size_t token_index = first_token + static_cast<size_t>(token);
            if (lane == 0 && token_index < static_cast<size_t>(M)) {
                const size_t out = token_index * static_cast<size_t>(N) + row;
                float value = sum;
                if (bias) value += bias[row];
                if (add_to_y) value += Y[out];
                Y[out] = value;
            }
        }
    }
};

inline void launch_gemm(sycl::queue& q, const uint8_t* W, const float* X, float* Y,
                        int N, int K, int M, const float* bias = nullptr, bool add_to_y = false,
                        uint32_t type = GGML_PTQ1_0) {
    require_in_order(q);
    checked_elems(N, K, "PTQ1_0 projection");
    checked_elems(M, K, "PTQ1_0 activation");
    if (!W || !X || !Y) throw std::invalid_argument("PTQ1_0 projection received a null pointer");
    if (K % 128 != 0) throw std::invalid_argument("PTQ1_0 projection K must be divisible by 128");
    const size_t jobs = checked_elems(N, M, "PTQ1_0 output");
    if (type == GGML_PTQ1_0) {
        if (M == 1) {
            const auto range = subgroup_range((static_cast<size_t>(N) + 3u) / 4u);
            q.submit([&](sycl::handler& h) {
                sycl::local_accessor<uint16_t, 1> lut(sycl::range<1>(256), h);
                h.parallel_for(range, Ptq1M1Kernel{W, X, Y, bias, N, K, add_to_y, lut});
            });
        } else if (M < 16) {
            const size_t tiles = (static_cast<size_t>(M) + 3u) / 4u;
            const auto range = subgroup_range(static_cast<size_t>(N) * tiles);
            q.parallel_for(range, Ptq1PrefillKernel<4>{W, X, Y, bias, N, K, M, add_to_y, tiles});
        } else {
            const size_t tiles = (static_cast<size_t>(M) + 15u) / 16u;
            const auto range = subgroup_range(static_cast<size_t>(N) * tiles);
            q.parallel_for(range, Ptq1PrefillKernel<16>{W, X, Y, bias, N, K, M, add_to_y, tiles});
        }
    } else if (type == GGML_PQ2_0) {
        const auto range = subgroup_range(jobs);
        q.parallel_for(range, PtqGemmKernel<false>{W, X, Y, bias, N, K, M, add_to_y});
    } else
        throw std::invalid_argument("unsupported Prism projection type");
}

template <bool DenseTrit>
struct PtqEmbedKernel {
    const uint8_t* W;
    const int32_t* tokens;
    float* out;
    int K, vocab_size;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t token_index = static_cast<size_t>(it.get_group(0));
        auto sg = it.get_sub_group();
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int32_t id = tokens[token_index];
        float* dst = out + token_index * static_cast<size_t>(K);
        if (id < 0 || id >= vocab_size) {
            for (size_t j = static_cast<size_t>(lane); j < static_cast<size_t>(K); j += 16u) dst[j] = 0.0f;
            return;
        }
        const uint8_t* row = W + static_cast<size_t>(id) * static_cast<size_t>(K / 128) * (DenseTrit ? 28u : 34u);
        for (int b = lane; b < K / 128; b += 16) {
            const uint8_t* blk = row + static_cast<size_t>(b) * (DenseTrit ? 28u : 34u);
            const float d = block_scale<DenseTrit>(blk);
#pragma unroll
            for (int j = 0; j < 128; ++j)
                dst[static_cast<size_t>(b) * 128u + static_cast<size_t>(j)] = static_cast<float>(quant_at<DenseTrit>(blk, j)) * d;
        }
    }
};

inline void launch_embed_lookup(sycl::queue& q, const uint8_t* W, const int32_t* tokens,
                                float* out, int M, int K, int vocab_size, uint32_t type = GGML_PTQ1_0) {
    require_in_order(q);
    checked_elems(M, K, "PTQ1_0 embedding output");
    if (!W || !tokens || !out) throw std::invalid_argument("PTQ1_0 embedding received a null pointer");
    if (K % 128 != 0 || vocab_size <= 0) throw std::invalid_argument("invalid PTQ1_0 embedding geometry");
    checked_elems(vocab_size, K, "Prism embedding weights");
    const auto range = subgroup_range(static_cast<size_t>(M));
    if (type == GGML_PTQ1_0)
        q.parallel_for(range, PtqEmbedKernel<true>{W, tokens, out, K, vocab_size});
    else if (type == GGML_PQ2_0)
        q.parallel_for(range, PtqEmbedKernel<false>{W, tokens, out, K, vocab_size});
    else
        throw std::invalid_argument("unsupported Prism embedding type");
}

struct PrismFwhtKernel {
    const float* X;
    const float* signs;
    float* Y;
    int K, block_size;
    float normalization;
    bool inverse;
    int perm_hd, perm_nk, perm_rep;
    sycl::local_accessor<float, 1> tile;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const size_t job = static_cast<size_t>(it.get_group(0));
        const size_t blocks_per_row = static_cast<size_t>(K / block_size);
        const size_t row_base = (job / blocks_per_row) * static_cast<size_t>(K);
        const size_t block_base = (job % blocks_per_row) * static_cast<size_t>(block_size);
        const int lane = static_cast<int>(it.get_local_linear_id());
        for (int i = lane; i < block_size; i += 16) {
            const size_t feature = block_base + static_cast<size_t>(i);
            size_t source = feature;
            if (perm_rep > 1) {
                // GGML's first dimension (within-head channel) is contiguous.
                // Gather [hd,nk,rep] into [hd,rep,nk] across the entire row.
                const size_t head = feature / perm_hd;
                const size_t nk = head / perm_rep, rep = head % perm_rep;
                source = (rep * perm_nk + nk) * perm_hd + feature % perm_hd;
            }
            float value = X[row_base + source];
            if (!inverse && signs) value *= signs[feature];
            tile[i] = value;
        }
        sycl::group_barrier(it.get_group());
        for (int width = 1; width < block_size; width <<= 1) {
            for (int pair = lane; pair < block_size / 2; pair += 16) {
                const int i = (pair / width) * (2 * width) + pair % width;
                const float a = tile[i], b = tile[i + width];
                tile[i] = a + b;
                tile[i + width] = a - b;
            }
            sycl::group_barrier(it.get_group());
        }
        for (int i = lane; i < block_size; i += 16) {
            const size_t feature = block_base + static_cast<size_t>(i);
            float value = tile[i] * normalization;
            if (inverse && signs) value *= signs[feature];
            Y[row_base + feature] = value;
        }
    }
};

// Wave-16W: B70_PTQ1_FAST_FWHT (default 1) runs block_size == 1024 through PrismFwht1024Kernel.
inline bool fast_fwht_enabled() {
    static const bool on = env_flag("B70_PTQ1_FAST_FWHT", true);
    return on;
}

// Four XOR exchanges implement a 16-point FWHT across SG16. The lower
// lane supplies the first operand for both outputs of each butterfly.
inline float fwht_sg16(sycl::sub_group sg, int lane, float value) {
#pragma unroll
    for (int mask = 1; mask < 16; mask <<= 1) {
        const float peer = sycl::permute_group_by_xor(sg, value, static_cast<uint32_t>(mask));
        value = (lane & mask) ? peer - value : value + peer;
    }
    return value;
}

// Four subgroups share one block. SLM transfers the sixteen 64-point
// transforms to the lanes that finish the sixty-four strided transforms.
template <bool Perm>
struct PrismFwht1024Kernel {
    static constexpr size_t group_size = 64;
    const float* X;
    const float* signs;
    float* Y;
    int K;
    float normalization;
    bool inverse;
    int perm_hd, perm_nk, perm_rep;
    sycl::local_accessor<float, 1> slm;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int sg_id = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t job = it.get_group(0);
        const size_t blocks_per_row = static_cast<size_t>(K / 1024);
        const size_t row_base = (job / blocks_per_row) * static_cast<size_t>(K);
        const size_t block_base = (job % blocks_per_row) * 1024u;

        for (int c = 0; c < 4; ++c) {
            const int base = (sg_id * 4 + c) * 64 + lane * 4;
            float v[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const size_t feature = block_base + static_cast<size_t>(base + j);
                size_t source = feature;
                if constexpr (Perm) {
                    const uint32_t f = static_cast<uint32_t>(feature), hd = static_cast<uint32_t>(perm_hd);
                    const uint32_t head = f / hd;
                    const uint32_t nk = head / perm_rep, rep = head % perm_rep;
                    source = (rep * static_cast<uint32_t>(perm_nk) + nk) * hd + f % hd;
                }
                float value = X[row_base + source];
                if (!inverse && signs) value *= signs[feature];
                v[j] = value;
            }

            const float a = v[0] + v[1], b = v[0] - v[1];
            const float c0 = v[2] + v[3], d = v[2] - v[3];
            v[0] = a + c0;
            v[1] = b + d;
            v[2] = a - c0;
            v[3] = b - d;
#pragma unroll
            for (int j = 0; j < 4; ++j)
                slm[base + j] = fwht_sg16(sg, lane, v[j]);
        }
        sycl::group_barrier(it.get_group());

        for (int r = 0; r < 16; ++r) {
            const int i = lane * 64 + sg_id * 16 + r;
            const size_t feature = block_base + static_cast<size_t>(i);
            float value = fwht_sg16(sg, lane, slm[i]) * normalization;
            if (inverse && signs) value *= signs[feature];
            Y[row_base + feature] = value;
        }
    }
};

// Forward: optional [hd,nk,rep] -> [hd,rep,nk] regroup, explicit signs, H/sqrt(block_size).
// Inverse: H/sqrt(block_size), then explicit signs. The normalized transform is self-inverse.
inline void launch_fwht(sycl::queue& q, const float* X, const float* signs, float* Y,
                        int M, int K, bool inverse = false,
                        int perm_hd = 0, int perm_nk = 0, int perm_rep = 0, int block_size = 1024) {
    require_in_order(q);
    checked_elems(M, K, "Prism FWHT");
    if (!X || !Y) throw std::invalid_argument("Prism FWHT received a null pointer");
    if (block_size <= 0 || (block_size & (block_size - 1)) || K % block_size != 0)
        throw std::invalid_argument("Prism FWHT block size must be a power of two dividing K");
    // B70 has ample SLM for the model's 4 KiB tile. Query larger optional tiles.
    if (block_size > 1024 && static_cast<size_t>(block_size) >
            q.get_device().get_info<sycl::info::device::local_mem_size>() / sizeof(float))
        throw std::invalid_argument("Prism FWHT block exceeds available local memory");
    if (perm_rep < 0 || perm_hd < 0 || perm_nk < 0)
        throw std::invalid_argument("negative Prism GDN permutation geometry");
    if (perm_rep > 1) {
        if (perm_hd <= 0 || perm_nk <= 0 || K % perm_hd || (K / perm_hd) % perm_nk ||
                K / perm_hd / perm_nk != perm_rep)
            throw std::invalid_argument("Prism GDN permutation does not cover K");
        if (inverse || X == Y)
            throw std::invalid_argument("Prism GDN permutation requires an out-of-place forward transform");
    }
    const size_t jobs = checked_elems(M, K / block_size, "Prism FWHT blocks");
    const float normalization = 1.0f / std::sqrt(static_cast<float>(block_size));
    if (block_size == 1024 && fast_fwht_enabled()) {
        constexpr size_t group_size = PrismFwht1024Kernel<false>::group_size;
        if (jobs > std::numeric_limits<uint32_t>::max() ||
            jobs > std::numeric_limits<size_t>::max() / group_size)
            throw std::overflow_error("Prism FWHT work-group count overflow");
        const sycl::nd_range<1> range(jobs * group_size, group_size);
        q.submit([&](sycl::handler& h) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(1024), h);
            if (perm_rep > 1)
                h.parallel_for(range, PrismFwht1024Kernel<true>{X, signs, Y, K, normalization, inverse,
                                                               perm_hd, perm_nk, perm_rep, slm});
            else
                h.parallel_for(range, PrismFwht1024Kernel<false>{X, signs, Y, K, normalization, inverse,
                                                                perm_hd, perm_nk, perm_rep, slm});
        });
        return;
    }
    const auto range = subgroup_range(jobs);
    q.submit([&](sycl::handler& cgh) {
        sycl::local_accessor<float, 1> tile(sycl::range<1>(static_cast<size_t>(block_size)), cgh);
        cgh.parallel_for(range, PrismFwhtKernel{X, signs, Y, K, block_size, normalization, inverse,
                                               perm_hd, perm_nk, perm_rep, tile});
    });
}

} // namespace b70::ptq10
