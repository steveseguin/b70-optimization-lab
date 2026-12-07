#pragma once
// Inkling-2-Mini projections, biased top-8 routing, mixed-quant experts and greedy head.
// Weight packers consume GGUF rows on the host. Launchers take device pointers on one
// in-order queue. The 16-bit halves and integer codes in the packed layouts are lossless.

// Native Inkling dense arithmetic. Attention uses a single three-part DPAS chain per
// 32 inputs (16 for Q6_K), with the scale applied before the ascending 256-input fold.
// The router and vocabulary head use the independent 32-product scalar FMA contract.
#include "gguf.hpp"
#include "xe2_nvfp4.hpp"
#include <bit>

#if !defined(__SYCL_DEVICE_ONLY__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpsabi"
#endif

namespace b70::inkling_ops {
namespace dense_detail {

inline float half_at(const uint8_t *p) {
    return static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(p[0] | (p[1] << 8))));
}

inline int q6_code(const uint8_t *block, int k) {
    const int bank = k / 128, part = k / 32 % 4, lane = k % 32;
    const int lo = (block[64 * bank + 32 * (part & 1) + lane] >> (part / 2 * 4)) & 15;
    const int hi = (block[128 + 32 * bank + lane] >> (2 * part)) & 3;
    return (lo | (hi << 4)) - 32;
}

inline float q6_scale(const uint8_t *block, int k) {
    return half_at(block + 208) * static_cast<int8_t>(block[192 + k / 16]);
}

template <uint32_t Type> inline float value(const uint8_t *row, int k) {
    if constexpr (Type == GGML_F32) {
        return reinterpret_cast<const float *>(row)[k];
    } else if constexpr (Type == GGML_F16) {
        return half_at(row + 2 * k);
    } else if constexpr (Type == GGML_Q6_K) {
        const uint8_t *b = row + 210 * (k / 256);
        return q6_scale(b, k % 256) * q6_code(b, k % 256);
    } else if constexpr (Type == GGML_IQ4_XS) {
        constexpr int8_t table[16] = {-127,-104,-83,-65,-49,-35,-22,-10,1,13,25,38,53,69,89,113};
        const uint8_t *b = row + 136 * (k / 256);
        const int chunk = k / 32 % 8;
        const int low = (b[4 + chunk / 2] >> (4 * (chunk % 2))) & 15;
        const int high = ((b[2 + chunk / 4] >> (2 * (chunk % 4))) & 3) << 4;
        const int code = (b[8 + chunk * 16 + k % 16] >> (4 * (k / 16 % 2))) & 15;
        return (half_at(b) * ((low | high) - 32)) * table[code];
    } else {
        static_assert(Type == GGML_Q4_K || Type == GGML_Q5_K);
        constexpr bool high_bits = Type == GGML_Q5_K;
        const uint8_t *b = row + (high_bits ? 176 : 144) * (k / 256);
        const uint8_t *s = b + 4;
        const int chunk = k / 32 % 8, lane = k % 32;
        const int scale = chunk < 4 ? s[chunk] & 63 : (s[chunk + 4] & 15) | ((s[chunk - 4] >> 6) << 4);
        const int min = chunk < 4 ? s[chunk + 4] & 63 : (s[chunk + 4] >> 4) | ((s[chunk] >> 6) << 4);
        int code = (b[(high_bits ? 48 : 16) + 32 * (chunk / 2) + lane] >> (4 * (chunk % 2))) & 15;
        if constexpr (high_bits) code |= ((b[16 + lane] >> chunk) & 1) << 4;
        return (half_at(b) * scale) * code - half_at(b + 2) * min;
    }
}

inline bool xmx_type(uint32_t type) {
    return type == GGML_Q8_0 || type == GGML_Q6_K || type == GGML_BF16;
}
inline size_t step_bytes(uint32_t type) { return type == GGML_BF16 ? 512u : 320u; }

struct KernelProperties {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};

template <uint32_t Type> struct ScalarProjection : KernelProperties {
    const uint8_t *weights;
    const float *x;
    float *y;
    size_t row_bytes;
    int rows, cols;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t index = it.get_global_linear_id() / 16;
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const uint8_t *w = weights + (index % rows) * row_bytes;
        const float *in = x + (index / rows) * cols;
        float sum = 0;
        for (int base = lane * 32; base < cols; base += 512) {
            float part = 0;
            #pragma unroll 4
            for (int i = 0; i < 32; ++i) part = sycl::fma(value<Type>(w, base + i), in[base + i], part);
            sum += part;
        }
        for (int d = 8; d; d /= 2) sum += sycl::permute_group_by_xor(sg, sum, d);
        if (!lane) y[index] = sum;
    }
};

template<uint32_t Type> inline void scalar(sycl::queue &q, const uint8_t *w, int rows, int cols,
                                            const float *x, int M, float *y) {
    const size_t stride = size_t(cols) / ggml_block_elems(Type) * ggml_block_bytes(Type);
    q.parallel_for(sycl::nd_range<1>(size_t(M) * rows * 16, 16),
                   ScalarProjection<Type>{{}, w, x, y, stride, rows, cols});
}

// In a 16x16 tile, lane n reads one output row. Each 32-bit word holds either
// four signed integer codes or two BF16 values in increasing K order.
template<uint32_t Type, int RC> struct AttentionProjection : KernelProperties {
    const uint32_t *weights;
    const float *x;
    float *y;
    int rows, cols, M;
    sycl::local_accessor<float, 1> partial;
    void operator()(sycl::nd_item<1> it) const {
        namespace nv = b70::nvfp4::detail;
        constexpr int words = Type == GGML_BF16 ? 128 : 80;
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id(), seg = sg.get_group_linear_id();
        const int segments = cols / 256, tiles = (rows + 15) / 16;
        const int tile = it.get_group_linear_id() % tiles;
        const int token0 = it.get_group_linear_id() / tiles * RC;
        const uint32_t *w = weights + (size_t(tile) * cols / 16 + seg * 16) * words;
        using A = typename nv::DV<RC>::A;
        using C = typename nv::DV<RC>::C;
        C subtotal = nv::c_zero<RC>(), chain = nv::c_zero<RC>();
        for (int step = 0; step < 16; ++step) {
            b70nv_int8 b;
            if constexpr (Type == GGML_BF16) {
                #pragma unroll
                for (int j = 0; j < 8; ++j) b[j] = static_cast<int>(w[j * 16 + lane]);
            } else {
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t v = w[j * 16 + lane];
                    #pragma unroll
                    for (int p = 0; p < 2; ++p) {
                        const float lo = static_cast<int8_t>(v >> (16 * p));
                        const float hi = static_cast<int8_t>(v >> (16 * p + 8));
                        b[2*j+p] = static_cast<int>((sycl::bit_cast<uint32_t>(lo) >> 16) | sycl::bit_cast<uint32_t>(hi));
                    }
                }
            }
            A a0{}, a1{}, a2{};
            #pragma unroll
            for (int r = 0; r < RC; ++r) {
                uint16_t a = 0, d = 0, e = 0;
                if (token0 + r < M)
                    nv::split3(x[size_t(token0 + r) * cols + seg * 256 + step * 16 + lane], a, d, e);
                nv::a_set<RC>(a0, r, static_cast<short>(a));
                nv::a_set<RC>(a1, r, static_cast<short>(d));
                nv::a_set<RC>(a2, r, static_cast<short>(e));
            }
            chain = nv::dpas<RC>(a0, b, chain);
            chain = nv::dpas<RC>(a1, b, chain);
            chain = nv::dpas<RC>(a2, b, chain);
            if (Type == GGML_Q6_K || (step & 1)) {
                const float scale = Type == GGML_BF16 ? 1.0f : sycl::bit_cast<float>(w[64 + lane]);
                if constexpr (RC == 1) subtotal = sycl::fma(scale, chain, subtotal);
                else {
                    #pragma unroll
                    for (int r = 0; r < RC; ++r) subtotal[r] = sycl::fma(scale, chain[r], subtotal[r]);
                }
                chain = nv::c_zero<RC>();
            }
            w += words;
        }
        #pragma unroll
        for (int r = 0; r < RC; ++r) partial[(seg * RC + r) * 16 + lane] = nv::c_get<RC>(subtotal,r);
        it.barrier(sycl::access::fence_space::local_space);
        if (!seg && tile * 16 + lane < rows) {
            #pragma unroll
            for (int r = 0; r < RC; ++r) if (token0 + r < M) {
                float total = 0;
                for (int g = 0; g < segments; ++g) total += partial[(g * RC + r) * 16 + lane];
                y[size_t(token0 + r) * rows + tile * 16 + lane] = total;
            }
        }
    }
};

template<uint32_t Type, int RC> inline void attention(sycl::queue &q, const uint8_t *p, int rows, int cols,
                                                       const float *x, int M, float *y) {
    const size_t wg = size_t(cols / 256) * 16;
    const size_t groups = size_t((rows+15)/16) * ((M+RC-1)/RC);
    q.submit([&](sycl::handler &h) {
        sycl::local_accessor<float,1> partial(wg * RC,h);
        h.parallel_for(sycl::nd_range<1>(groups * wg, wg),
                       AttentionProjection<Type,RC>{{},reinterpret_cast<const uint32_t*>(p),x,y,rows,cols,M,partial});
    });
}

struct Embed : KernelProperties {
    const uint8_t *table;
    const int32_t *ids;
    float *y;
    int cols;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        const int k = i % cols;
        const uint8_t *b = table + (size_t(ids[i / cols]) * (cols/32) + k/32) * 34;
        y[i] = static_cast<int8_t>(b[2 + k % 32]) * half_at(b);
    }
};

} // namespace dense_detail

inline size_t dense_bytes(uint32_t type, int rows, int cols) {
    if (rows <= 0 || cols <= 0 || cols % ggml_block_elems(type))
        throw std::invalid_argument("Inkling dense matrix dimensions");
    if (dense_detail::xmx_type(type)) {
        if (cols % 256 || cols > 4096) throw std::invalid_argument("Inkling attention projection K");
        return ((size_t(rows)+15)/16) * (cols/16) * dense_detail::step_bytes(type);
    }
    return size_t(rows) * (cols/ggml_block_elems(type)) * ggml_block_bytes(type);
}

// Distinct src/dst, independently packable at 16-row boundaries. All padding is initialized.
inline void pack_dense(uint32_t type, int rows, int cols, const uint8_t *raw, uint8_t *dst) {
    const size_t bytes = dense_bytes(type,rows,cols);
    if (!raw || !dst) throw std::invalid_argument("Inkling dense matrix data");
    if (!dense_detail::xmx_type(type)) { std::memcpy(dst,raw,bytes); return; }
    std::memset(dst,0,bytes);
    const size_t stride = size_t(cols/ggml_block_elems(type)) * ggml_block_bytes(type);
    const size_t tile_bytes = dense_detail::step_bytes(type);
    for (int r = 0; r < rows; ++r) {
        const uint8_t *row = raw + size_t(r) * stride;
        uint8_t *tile = dst + size_t(r/16) * (cols/16) * tile_bytes;
        const int lane = r % 16;
        for (int k = 0; k < cols; k += 16, tile += tile_bytes) {
            if (type == GGML_BF16) {
                for (int p = 0; p < 8; ++p)
                    std::memcpy(tile + (p * 16 + lane) * 4, row + (k + p * 2) * 2, 4);
                continue;
            }
            float scale;
            if (type == GGML_Q8_0) {
                const uint8_t *b = row + 34 * (k/32);
                scale = dense_detail::half_at(b);
                for (int j = 0; j < 4; ++j)
                    std::memcpy(tile + (j * 16 + lane) * 4, b + 2 + k%32 + 4*j, 4);
            } else {
                const uint8_t *b = row + 210 * (k/256);
                scale = dense_detail::q6_scale(b,k%256);
                for (int j = 0; j < 16; ++j)
                    tile[(j/4*16 + lane)*4 + j%4] = static_cast<uint8_t>(dense_detail::q6_code(b,k%256+j));
            }
            std::memcpy(tile + 256 + lane * 4,&scale,4);
        }
    }
}

inline void dense(sycl::queue &q, uint32_t type, const uint8_t *packed, int rows, int cols,
                  const float *x, int M, float *y) {
    if (!packed || !x || !y || rows <= 0 || M <= 0 || cols <= 0 || cols % 32)
        throw std::invalid_argument("Inkling dense projection");
    dense_bytes(type,rows,cols);
    auto run = [&]<uint32_t T>() {
        if (M == 1) dense_detail::attention<T,1>(q,packed,rows,cols,x,M,y);
        else dense_detail::attention<T,4>(q,packed,rows,cols,x,M,y);
    };
    switch(type) {
    case GGML_Q8_0: run.template operator()<GGML_Q8_0>(); break;
    case GGML_BF16: run.template operator()<GGML_BF16>(); break;
    case GGML_Q6_K: run.template operator()<GGML_Q6_K>(); break;
    case GGML_F32: dense_detail::scalar<GGML_F32>(q,packed,rows,cols,x,M,y); break;
    case GGML_F16: dense_detail::scalar<GGML_F16>(q,packed,rows,cols,x,M,y); break;
    case GGML_Q4_K: dense_detail::scalar<GGML_Q4_K>(q,packed,rows,cols,x,M,y); break;
    case GGML_Q5_K: dense_detail::scalar<GGML_Q5_K>(q,packed,rows,cols,x,M,y); break;
    case GGML_IQ4_XS: dense_detail::scalar<GGML_IQ4_XS>(q,packed,rows,cols,x,M,y); break;
    default: throw std::invalid_argument("Inkling dense weight type");
    }
}

// Look up token embeddings directly in the original Q8_0 rows.
inline void embedding_q8(sycl::queue &q, const uint8_t *raw, const int32_t *ids, int M, int cols, float *y) {
    if (!raw || !ids || !y || M <= 0 || cols <= 0 || cols % 32) throw std::invalid_argument("Inkling embedding");
    q.parallel_for(sycl::nd_range<1>(size_t(M)*cols,16),dense_detail::Embed{{},raw,ids,y,cols});
}
} // namespace b70::inkling_ops
#if !defined(__SYCL_DEVICE_ONLY__)
#pragma clang diagnostic pop
#endif
// A vocabulary row is a sequence of 256-weight tiles. Store each tile in seven
// planes of eight words: four low-nibble planes, two high-bit planes, and the
// original half d / signed scale pair. Lane c reads chunk c mod 8. There is no
// intermediate quantization and the Win #62 sequence of rounded operations
// is the same as the raw Q6 head.
namespace b70::inkling_ops {
inline size_t head_bytes(int rows, int cols) {
    if (rows <= 0 || cols <= 0 || cols % 256) throw std::invalid_argument("Q6 vocabulary shape");
    return size_t(rows) * (cols/32) * 7 * sizeof(uint32_t);
}
inline void pack_head(int rows, int cols, const uint8_t *src, uint32_t *dst) {
    (void)head_bytes(rows,cols);
    if (!src || !dst) throw std::invalid_argument("Q6 vocabulary data");
    const size_t blocks = size_t(rows) * (cols/256);
    for (size_t b = 0; b < blocks; ++b) {
        const uint8_t *w = src + b*210;
        uint32_t *tile = dst + b*56;
        for (int c = 0; c < 8; ++c) {
            uint32_t lo[4]{}, hi[2]{};
            for (int i = 0; i < 32; ++i) {
                const uint32_t bits = static_cast<uint32_t>(dense_detail::q6_code(w,c*32+i) + 32);
                lo[i/8] |= (bits & 15) << (4*(i%8));
                hi[i/16] |= (bits >> 4) << (2*(i%16));
            }
            for (int p = 0; p < 4; ++p) tile[p*8+c] = lo[p];
            for (int p = 0; p < 2; ++p) tile[(p+4)*8+c] = hi[p];
            tile[48+c] = uint32_t(w[208]) | (uint32_t(w[209]) << 8) |
                         (uint32_t(w[192+2*c]) << 16) | (uint32_t(w[193+2*c]) << 24);
        }
    }
}

namespace dense_detail {
template <int MT> struct PackedHead : KernelProperties {
    const uint32_t *weights;
    const float *x;
    float *out;
    int cols, rows, M;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const int row_groups = (rows + 7)/8;
        const int row = (it.get_group_linear_id() % row_groups) * 8 + sg.get_group_linear_id();
        if (row >= rows) return;
        const int token0 = it.get_group_linear_id()/row_groups * MT;
        const uint32_t *base = weights + size_t(row) * (cols/32) * 7;
        float sum[MT]{};
        for (int c = lane; c < cols/32; c += 16) {
            const uint32_t *tile = base + (c/8)*56 + c%8;
            const uint32_t hdr = tile[48];
            const float d = static_cast<float>(sycl::bit_cast<sycl::half>(static_cast<uint16_t>(hdr)));
            float part[MT]{};
            #pragma unroll
            for (int half = 0; half < 2; ++half) {
                const float ds = d * static_cast<int8_t>(hdr >> (16+8*half));
                const uint32_t hi = tile[(4+half)*8];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    const uint32_t lo = tile[(2*half+j)*8];
                    #pragma unroll
                    for (int k = 0; k < 8; ++k) {
                        const int code = ((lo >> (k*4)) & 15) | (((hi >> (j*16+k*2)) & 3) << 4);
                        const float w = ds * (code-32);
                        #pragma unroll
                        for (int m = 0; m < MT; ++m) {
                            const int token = sycl::min(token0+m,M-1);
                            part[m] = sycl::fma(w,x[size_t(token)*cols+c*32+half*16+j*8+k],part[m]);
                        }
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < MT; ++m) sum[m] += part[m];
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            for (int delta = 8; delta; delta /= 2) sum[m] += sycl::permute_group_by_xor(sg,sum[m],delta);
            if (!lane && token0+m<M) out[size_t(token0+m)*rows+row] = sum[m];
        }
    }
};

struct CapPart : KernelProperties {
    float *logits;
    int32_t *parts;
    int stride, vocab;
    float cap, inv;
    void operator()(sycl::nd_item<1> it) const {
        const size_t group = it.get_group_linear_id(), row = group/64;
        const int local = it.get_local_linear_id(), block = group%64;
        float best = -std::numeric_limits<float>::infinity();
        int index = vocab;
        for (int k = block*128+local; k < stride; k += 64*128) {
            const float v = cap>0 ? sycl::tanh(logits[row*stride+k]*inv)*cap : logits[row*stride+k];
            logits[row*stride+k] = v;
            if (k < vocab && (index == vocab || v > best)) { best = v; index = k; }
        }
        const float max = sycl::reduce_over_group(it.get_group(),best,sycl::maximum<float>());
        const int first = sycl::reduce_over_group(it.get_group(),best == max ? index : vocab,sycl::minimum<int>());
        if (!local) parts[group] = first;
    }
};
struct FoldIds : KernelProperties {
    const float *logits;
    const int32_t *parts;
    int32_t *ids;
    int stride, vocab;
    void operator()(sycl::nd_item<1> it) const {
        const int k = parts[it.get_global_linear_id()];
        const size_t row = it.get_group_linear_id();
        const float v = k < vocab ? logits[row * stride + k] : -std::numeric_limits<float>::infinity();
        const float max = sycl::reduce_over_group(it.get_group(),v,sycl::maximum<float>());
        const int first = sycl::reduce_over_group(it.get_group(),v == max ? k : vocab,sycl::minimum<int>());
        if (!it.get_local_linear_id()) ids[row] = first;
    }
};
} // namespace dense_detail

inline void output_q6(sycl::queue &q, const uint32_t *w, int rows, int cols, const float *x, int M, float *logits) {
    (void)head_bytes(rows,cols);
    if (!w || !x || !logits || M <= 0) throw std::invalid_argument("Q6 vocabulary projection");
    auto run = [&]<int MT>() {
        const size_t groups = (size_t(rows)+7)/8 * ((size_t(M)+MT-1)/MT);
        q.parallel_for(sycl::nd_range<1>(groups*128,128),dense_detail::PackedHead<MT>{{},w,x,logits,cols,rows,M});
    };
    if (M==1) run.template operator()<1>();
    else run.template operator()<4>();
}
inline void softcap_argmax(sycl::queue &q, float *logits, int M, int stride, int vocab, float cap,
                                int32_t *ids, int32_t *parts) {
    if (!logits || !ids || !parts || M <= 0 || stride < vocab || vocab <= 0 || !std::isfinite(cap))
        throw std::invalid_argument("Inkling parallel softcap and argmax");
    q.parallel_for(sycl::nd_range<1>(size_t(M)*64*128,128),
                   dense_detail::CapPart{{},logits,parts,stride,vocab,cap,cap>0 ? 1.0f/cap : 0.0f});
    q.parallel_for(sycl::nd_range<1>(size_t(M)*64,64),dense_detail::FoldIds{{},logits,parts,ids,stride,vocab});
}
} // namespace b70::inkling_ops

namespace b70::inkling_ops {

// A subgroup owns one token. The probabilities used as mixture weights exclude the
// ranking bias. Both the per-lane comparison order and the lower-id tiebreak are
// significant (including when the first score in a lane is a NaN).
struct ExpertRoute {
    const float *logits, *bias;
    float scale;
    int32_t *ids;
    float *weights;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int lane = sg.get_local_linear_id();
        const size_t t = it.get_group(0);
        float scores[8], probs[8];
#pragma unroll
        for (int u = 0; u < 8; ++u) {
            const int e = lane + u * 16;
            probs[u] = 1.f / (1.f + sycl::exp(-logits[t * 128 + e]));
            scores[u] = bias ? probs[u] + bias[e] : probs[u];
        }
        float sum = 0.f, my_weight = 0.f;
        int my_id = 0;
#pragma unroll
        for (int k = 0; k < 8; ++k) {
            float best = scores[0];
            int id = lane;
#pragma unroll
            for (int u = 1; u < 8; ++u) {
                const bool take = scores[u] > best;
                id = take ? lane + 16 * u : id;
                best = take ? scores[u] : best;
            }
            const float max_score = sycl::reduce_over_group(sg, best, sycl::maximum<float>());
            const int winner = sycl::reduce_over_group(sg, best == max_score ? id : 128, sycl::minimum<int>());
            float p = probs[0];
#pragma unroll
            for (int u = 0; u < 8; ++u) {
                if ((winner >> 4) == u) p = probs[u];
                if (lane + u * 16 == winner) scores[u] = -std::numeric_limits<float>::infinity();
            }
            const float weight = sycl::select_from_group(sg, p, winner & 15);
            sum += weight;
            if (lane == k) { my_weight = weight; my_id = winner; }
        }
        if (lane < 8) {
            ids[t * 8 + lane] = my_id;
            weights[t * 8 + lane] = (my_weight / (sum + 1e-20f)) * scale;
        }
    }
};
inline void route(sycl::queue &q, const float *logits, const float *bias, float scale,
                  int32_t *ids, float *weights, int M) {
    if (M < 1 || !logits || !ids || !weights) throw std::invalid_argument("Inkling router inputs");
    q.parallel_for(sycl::nd_range<1>(size_t(M) * 16, 16), ExpertRoute{logits, bias, scale, ids, weights});
}

namespace expert_detail {
template <int T>
constexpr bool affine = T == GGML_Q4_K || T == GGML_Q5_K;
template <int T>
constexpr int block_bytes = T == GGML_Q4_K ? 144 : T == GGML_Q5_K ? 176 :
                            T == GGML_IQ4_XS ? 136 : T == GGML_Q5_0 ? 22 : 18;
template <int T>
constexpr int block_cols = affine<T> || T == GGML_IQ4_XS ? 256 : 32;

template <int T>
inline void block_params(const uint8_t *block, int sub, float &scale, float &offset) {
    const float d = static_cast<float>(sycl::bit_cast<sycl::half>(rd_u16(block)));
    if constexpr (affine<T>) {
        uint8_t sc, mn;
        get_scale_min_k4(sub, block + 4, sc, mn);
        scale = d * float(sc);
        const float m = static_cast<float>(sycl::bit_cast<sycl::half>(rd_u16(block + 2))) * float(mn);
        offset = sycl::fma(scale, T == GGML_Q5_K ? 16.f : 8.f, -m);
    } else if constexpr (T == GGML_IQ4_XS) {
        const int ls = ((block[4 + (sub >> 1)] >> (4 * (sub & 1))) & 15) |
                       (((rd_u16(block + 2) >> (2 * sub)) & 3) << 4);
        scale = d * float(ls - 32);
    } else {
        scale = d;
    }
}

template <int T>
inline float signed_code(const uint8_t *block, int sub, int k) {
    if constexpr (affine<T>) {
        constexpr int start = T == GGML_Q5_K ? 48 : 16;
        const uint8_t q = block[start + 32 * (sub >> 1) + k];
        const int lo = (q >> (4 * (sub & 1))) & 15;
        if constexpr (T == GGML_Q5_K) return float((lo | (((block[16 + k] >> sub) & 1) << 4)) - 16);
        else return float(lo - 8);
    } else if constexpr (T == GGML_Q5_0) {
        const int lo = (block[6 + (k & 15)] >> ((k >> 4) * 4)) & 15;
        const int hi = (block[2 + (k >> 3)] >> (k & 7)) & 1;
        return float((lo | (hi << 4)) - 16);
    } else {
        const uint8_t q = T == GGML_IQ4_XS ? block[8 + 16 * sub + (k & 15)] : block[2 + (k & 15)];
        return iq4nl_val((q >> ((k >> 4) * 4)) & 15);
    }
}

struct CompensatedSum {
    const float *X;
    float *sums;
    size_t count;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<1> it) const {
        const size_t b = it.get_global_linear_id();
        if (b >= count) return;
        float s = 0.f, c = 0.f;
        for (int i = 0; i < 32; ++i) {
            const float v = X[32 * b + i], t = s + v;
            c += sycl::fabs(s) >= sycl::fabs(v) ? (s - t) + v : (v - t) + s;
            s = t;
        }
        sums[b] = s + c;
    }
};

} // namespace expert_detail
} // namespace b70::inkling_ops

namespace b70::inkling_ops {
namespace expert_fast_detail {
inline bool supported(int type) {
    return type == GGML_Q4_K || type == GGML_Q5_K || type == GGML_IQ4_XS ||
           type == GGML_Q5_0 || type == GGML_IQ4_NL;
}
inline size_t unit_words(bool affine) { return (affine ? 10 : 9) * 16; }
template<int T>
inline void pack(const uint8_t *raw, int rows, int cols, uint32_t *dst) {
    using namespace expert_detail;
    const size_t rb = size_t(cols / block_cols<T>) * block_bytes<T>, blocks = cols / 32;
    constexpr bool affine_t = affine<T>;
    const size_t words = unit_words(affine_t);
    for (int r = 0; r < rows; ++r) {
        const int lane = r & 15;
        for (size_t b = 0; b < blocks; ++b) {
            const uint8_t *src = raw + size_t(r) * rb + b / (block_cols<T> / 32) * block_bytes<T>;
            const int sub = int(b % (block_cols<T> / 32));
            uint32_t *dst_row = dst + (size_t(r / 16) * blocks + b) * words + lane;
            float scale, offset = 0;
            block_params<T>(src, sub, scale, offset);
            dst_row[8 * 16] = std::bit_cast<uint32_t>(scale);
            if constexpr (affine_t) dst_row[9 * 16] = std::bit_cast<uint32_t>(offset);
            for (int i = 0; i < 8; ++i) {
                uint32_t codes = 0;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const int q = static_cast<int>(signed_code<T>(src, sub, 4 * i + j));
                    codes |= uint32_t(q & 255) << (8 * j);
                }
                dst_row[i * 16] = codes;
            }
        }
    }
}

#if !defined(__SYCL_DEVICE_ONLY__)
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wpsabi"
#endif
template <int R, bool Gate, bool Affine>
struct TailProduct {
    const uint32_t *W;
    const float *input, *sums, *scales;
    const int32_t *ids, *ntiles, *tile_n, *tile_slot, *tile_exp;
    const uint16_t *parts;
    float *output;
    int rows, cols, segments;
    float beta, linear_beta;
    sycl::local_accessor<float, 1> partial;
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
    void operator()(sycl::nd_item<2> it) const {
        const auto sg = it.get_sub_group();
        const int w = sg.get_group_linear_id(), lane = sg.get_local_linear_id();
        const int seg = w % segments, side = w / segments;
        const int task = it.get_group(0), row_tile = it.get_group(1);
        const int first = R == 1 ? 0 : (task & 1) * R;
        const int tile = R == 1 ? task : task / 2;
        int slots[R], expert;
        if constexpr (R == 1) {
            expert = ids[task]; slots[0] = task;
            if (expert < 0 || expert >= 128) return;
        } else {
            if (tile >= *ntiles || first >= tile_n[tile]) return;
            expert = tile_exp[tile];
#pragma unroll
            for (int r = 0; r < R; ++r) slots[r] = first + r < tile_n[tile] ? tile_slot[tile * 16 + first + r] : -1;
        }
        constexpr int words = (Affine ? 10 : 9) * 16;
        const int nb = cols / 32;
        const size_t wt_tile = (size_t(expert) * (Gate ? 2 : 1) + side) * (rows / 16) + row_tile;
        const uint32_t *weights = W + wt_tile * nb * words;
        using namespace nvfp4::detail;
        auto group = c_zero<R>();
        for (int b = seg * 8; b < sycl::min(seg * 8 + 8, nb); ++b) {
            const uint32_t *p = weights + size_t(b) * words + lane;
            auto acc = c_zero<R>();
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                typename DV<R>::A a0{}, a1{}, a2{};
                if constexpr (R == 1) {
                    uint16_t v0, v1, v2;
                    split3(input[size_t(Gate ? task / 8 : task) * cols + b * 32 + h * 16 + lane], v0, v1, v2);
                    a0 = sycl::bit_cast<short>(v0); a1 = sycl::bit_cast<short>(v1); a2 = sycl::bit_cast<short>(v2);
                } else {
                    const uint16_t *pa = parts + ((size_t(tile) * (cols / 16) + 2 * b + h) * 3 * 16 + first) * 16;
                    a0 = sycl::bit_cast<b70nv_short8>(block_read8(pa, lane));
                    a1 = sycl::bit_cast<b70nv_short8>(block_read8(pa + 256, lane));
                    a2 = sycl::bit_cast<b70nv_short8>(block_read8(pa + 512, lane));
                }
#ifdef __SYCL_DEVICE_ONLY__
                b70nv_int8 B;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const uint32_t c = p[(4 * h + j) * 16];
#pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const float x = float(static_cast<int8_t>(c >> (16 * i)));
                        const float y = float(static_cast<int8_t>(c >> (16 * i + 8)));
                        B[2 * j + i] = sycl::bit_cast<int>((sycl::bit_cast<uint32_t>(x) >> 16) |
                                                            (sycl::bit_cast<uint32_t>(y) & 0xffff0000u));
                    }
                }
                acc = dpas<R>(a0, B, acc); acc = dpas<R>(a1, B, acc); acc = dpas<R>(a2, B, acc);
#else
                (void)a0; (void)a1; (void)a2;
#endif
            }
            const float scale = sycl::bit_cast<float>(p[8 * 16]);
            const float offset = Affine ? sycl::bit_cast<float>(p[9 * 16]) : 0.f;
#pragma unroll
            for (int r = 0; r < R; ++r) {
                float g = sycl::fma(scale, c_get<R>(acc, r), c_get<R>(group, r));
                if constexpr (Affine) g = sycl::fma(offset, slots[r] < 0 ? 0.f : sums[size_t(slots[r] / 8) * nb + b], g);
                if constexpr (R == 1) group = g;
                else group[r] = g;
            }
        }
#pragma unroll
        for (int r = 0; r < R; ++r) partial[(w * R + r) * 16 + lane] = c_get<R>(group, r);
        sycl::group_barrier(it.get_group());
        for (int r = w; r < R; r += segments * (Gate ? 2 : 1)) {
            if (slots[r] < 0) continue;
            float g = 0.f, u = 0.f;
            for (int s = 0; s < segments; ++s) {
                g += partial[(s * R + r) * 16 + lane];
                if constexpr (Gate) u += partial[((s + segments) * R + r) * 16 + lane];
            }
            const float value = Gate ? act_eval(int(nvfp4::Act::SITU), g, u, scales ? scales[expert] : 1.f,
                                                 scales != nullptr, beta, linear_beta) : g;
            output[size_t(slots[r]) * rows + row_tile * 16 + lane] = value;
        }
    }
};
#if !defined(__SYCL_DEVICE_ONLY__)
#pragma clang diagnostic pop
#endif

template<int R, bool Gate, bool Affine>
inline void project(sycl::queue &q, nvfp4::Workspace &ws, const uint8_t *W, const float *in, const float *sums,
                    const float *esc, const int32_t *ids, float *out, int M, int rows, int cols, float beta, float lb) {
    const int segments = (cols + 255) / 256;
    const size_t wg = 16u * segments * (Gate ? 2 : 1);
    int tasks = M * 8;
    if constexpr (R == 8) {
        const int mt = nvfp4::max_tiles_for(M, 8, 128);
        tasks = 2 * mt;
        nvfp4::detail::launch_split<nvfp4::detail::ROWS_TILES>(q, ws, in, cols, Gate ? 8 : 1, M, cols, mt);
    }
    q.submit([&](sycl::handler &cgh) {
        sycl::local_accessor<float,1> partial(wg * R, cgh);
        cgh.parallel_for(sycl::nd_range<2>({size_t(tasks), size_t(rows / 16) * wg}, {1, wg}),
            TailProduct<R,Gate,Affine>{reinterpret_cast<const uint32_t*>(W), in, sums, esc, ids, ws.ntiles,
                ws.tile_n, ws.tile_slot, ws.tile_exp, ws.parts, out, rows, cols, segments, beta, lb, partial});
    });
}
} // namespace expert_fast_detail

inline size_t packed_tail_bytes(int type, int rows, int cols) {
    const bool down = type == GGML_Q5_0 || type == GGML_IQ4_NL;
    if (!expert_fast_detail::supported(type) || rows != 2304 || cols != (down ? 1152 : 2304))
        throw std::invalid_argument("Inkling packed tail shape or type");
    return size_t(rows / 16) * (cols / 32) * expert_fast_detail::unit_words(type == GGML_Q4_K || type == GGML_Q5_K) * 4;
}
inline void pack_tail_host(int type, const uint8_t *raw, int rows, int cols, uint32_t *dst) {
    (void)packed_tail_bytes(type, rows, cols);
    if (!raw || !dst) throw std::invalid_argument("Inkling packed tail pointer");
    using namespace expert_fast_detail;
    switch (type) {
        case GGML_Q4_K:  pack<GGML_Q4_K>(raw,rows,cols,dst); break;
        case GGML_Q5_K:  pack<GGML_Q5_K>(raw,rows,cols,dst); break;
        case GGML_IQ4_XS: pack<GGML_IQ4_XS>(raw,rows,cols,dst); break;
        case GGML_Q5_0:  pack<GGML_Q5_0>(raw,rows,cols,dst); break;
        case GGML_IQ4_NL: pack<GGML_IQ4_NL>(raw,rows,cols,dst); break;
    }
}
inline void experts(sycl::queue &q, nvfp4::Workspace &ws, const uint8_t *gu, int gt, const uint8_t *dn, int dt,
                                const float *gs, const float *ds, const float *X, const int32_t *ids, const float *wt,
                                float *H, float *out, int M, int E, int FF, float beta, float lb) {
    if (!gu || !dn || !X || !ids || !wt || !H || !out || E != 2304 || FF != 1152 ||
        M < 1 || M > ws.max_tokens || M > std::numeric_limits<int>::max() / 8 || ws.max_k < E ||
        ws.max_n < E || ws.n_exp != 128 || ws.top_k != 8 || !ws.y || !ws.ntiles || !ws.tile_n ||
        !ws.tile_exp || !ws.tile_slot || !ws.parts || !ws.xparts || !ws.hparts || !ws.lead ||
        !q.is_in_order() || !std::isfinite(beta) || beta <= 0.0f || !std::isfinite(lb))
        throw std::invalid_argument("Inkling expert inputs");
    if (ws.max_tiles < nvfp4::max_tiles_for(M, 8, 128)) throw std::invalid_argument("Inkling expert workspace capacity");
    if (gt == GGML_NVFP4 && dt == GGML_NVFP4) {
        nvfp4::launch_nvfp4_moe_gate_up_act(q, &ws, reinterpret_cast<const uint32_t*>(gu), X,
            ids, gs, H, M, 8, FF, E, {nvfp4::Act::SITU, beta, lb}, 0, 128);
        nvfp4::launch_nvfp4_moe_down_reduce(q, &ws, reinterpret_cast<const uint32_t*>(dn), H,
            ids, wt, ds, out, M, 8, E, FF, false, 0, 128, true);
        return;
    }
    if (!(gt == GGML_Q4_K || gt == GGML_Q5_K || gt == GGML_IQ4_XS) || !(dt == GGML_Q5_0 || dt == GGML_IQ4_NL))
        throw std::invalid_argument("Inkling packed tail weight formats");
    if (gt != GGML_IQ4_XS) {
        const size_t count = size_t(M) * (E / 32);
        q.parallel_for(sycl::nd_range<1>((count + 15) / 16 * 16,16), expert_detail::CompensatedSum{X, ws.y, count});
    }
    auto run = [&]<int R>() {
        using namespace expert_fast_detail;
        if (gt == GGML_IQ4_XS) project<R,true,false>(q,ws,gu,X,nullptr,gs,ids,H,M,FF,E,beta,lb);
        else project<R,true,true>(q,ws,gu,X,ws.y,gs,ids,H,M,FF,E,beta,lb);
        project<R,false,false>(q,ws,dn,H,nullptr,nullptr,ids,ws.y,M,E,FF,beta,lb);
    };
    if (M <= 8) run.template operator()<1>();
    else {
        nvfp4::detail::launch_group(q,ws,ids,M*8,0,128);
        run.template operator()<8>();
    }
    nvfp4::detail::CombineK combine;
    combine.Y=ws.y; combine.ids=ids; combine.wts=wt; combine.escale=ds; combine.out=out;
    combine.M=M; combine.top_k=8; combine.E=E; combine.exp_hi=128; combine.full=true;
    q.parallel_for(sycl::nd_range<2>({size_t(M),size_t(E)}, {1,256}),combine);
}
} // namespace b70::inkling_ops
