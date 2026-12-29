#pragma once
// Canonical GGML I-quant GEMM/GEMV and fused MoE kernels for Xe2.
// Tables and dequantization formulas follow llama.cpp ggml-common.h/ggml-quants.c.
// All GGUF accesses are byte-assembled: packed superblocks need no pointer casts.

#include "device.hpp"
#include "gguf.hpp"

#include <sycl/sycl.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>

#include <algorithm>
#include <atomic>
#include <cinttypes>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <type_traits>
#include <vector>

namespace b70 {
namespace iquant_detail {

constexpr int SG = 16;
constexpr int WG_SG = 8;
constexpr int DENSE_MTILE = 8;

// kmask_iq2xs, ksigns_iq2xs and the IQ2 / IQ3 grids live in gguf.hpp (b70::iquant_detail, next to iq1s_grid) so
// the host-only dequant_row decodes every I-quant with the same tables this file copies into DeviceLut.

inline constexpr int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};


struct DeviceLut {
    uint8_t kmask[8];
    uint8_t ksigns[128];
    uint64_t iq2xxs[256];
    uint64_t iq2xs[512];
    uint64_t iq2s[1024];
    uint32_t iq3xxs[256];
    uint32_t iq3s[512];
    alignas(16) float iq3s_float[512 * 16 * 4];
    alignas(16) float iq3s_positive[512 * 4];
    uint64_t iq1s[2048];
    int8_t iq4nl[16];
};

inline const DeviceLut& host_lut() {
    static const DeviceLut h = [] {
        DeviceLut v;
        std::copy_n(kmask_iq2xs, 8, v.kmask);
        std::copy_n(ksigns_iq2xs, 128, v.ksigns);
        std::copy_n(iq2xxs_grid, 256, v.iq2xxs);
        std::copy_n(iq2xs_grid, 512, v.iq2xs);
        std::copy_n(iq2s_grid, 1024, v.iq2s);
        std::copy_n(iq3xxs_grid, 256, v.iq3xxs);
        std::copy_n(iq3s_grid, 512, v.iq3s);
        for (int s = 0; s < 16; ++s) {
            for (int g = 0; g < 512; ++g) {
                for (int j = 0; j < 4; ++j) {
                    const int x = static_cast<int>((iq3s_grid[g] >> (8 * j)) & 255u);
                    v.iq3s_float[(s * 512 + g) * 4 + j] =
                        static_cast<float>((s & (1 << j)) ? -x : x);
                }
            }
        }
        // M=1 benefits from an L1-resident positive table; sign XOR is exact
        // because every IQ3_S grid magnitude is a nonzero integer in [1,15].
        for (int g = 0; g < 512; ++g) {
            for (int j = 0; j < 4; ++j) {
                const int x = static_cast<int>((iq3s_grid[g] >> (8 * j)) & 255u);
                v.iq3s_positive[g * 4 + j] = static_cast<float>(x);
            }
        }
        std::copy_n(iq1s_grid, 2048, v.iq1s);
        std::copy_n(kvalues_iq4nl, 16, v.iq4nl);
        return v;
    }();
    return h;
}

struct LutCacheEntry {
    sycl::context ctx;
    sycl::device dev;
    const DeviceLut* ptr;
};

inline const DeviceLut* device_lut(sycl::queue& q) {
    static std::mutex mu;
    static std::vector<LutCacheEntry> cache;
    const sycl::context ctx = q.get_context();
    const sycl::device dev = q.get_device();
    std::lock_guard<std::mutex> lock(mu);
    for (const auto& e : cache) {
        if (e.ctx == ctx && e.dev == dev) return e.ptr;
    }
    auto* p = sycl::malloc_device<DeviceLut>(1, dev, ctx);
    if (!p) return nullptr;
    try {
        // Use a dedicated event-producing queue so callers with discard_events
        // never throw errc::invalid on .wait() and never stall behind unrelated work.
        sycl::queue init_q(ctx, dev, sycl::property::queue::in_order{});
        init_q.memcpy(p, &host_lut(), sizeof(DeviceLut));
        init_q.wait_and_throw();
        cache.push_back({ctx, dev, p});
    } catch (...) {
        sycl::free(p, ctx);
        throw;
    }
    return p;
}

inline constexpr bool supported(uint32_t t) {
    return t == GGML_IQ1_S || t == GGML_IQ1_M || t == GGML_IQ2_XXS || t == GGML_IQ2_XS ||
           t == GGML_IQ2_S || t == GGML_IQ3_XXS || t == GGML_IQ3_S ||
           t == GGML_IQ4_XS || t == GGML_Q2_0;
}

inline constexpr size_t block_bytes(uint32_t t) {
    switch (t) {
        case GGML_Q2_0:    return 18;
        case GGML_IQ1_S:   return 50;
        case GGML_IQ1_M:   return 56;
        case GGML_IQ2_XXS: return 66;
        case GGML_IQ2_XS:  return 74;
        case GGML_IQ2_S:   return 82;
        case GGML_IQ3_XXS: return 98;
        case GGML_IQ3_S:   return 110;
        case GGML_IQ4_XS:  return 136;
        default:           return 0;
    }
}

inline size_t row_bytes(uint32_t t, int k) {
    return t == GGML_Q2_0 ? static_cast<size_t>(k / 64) * 18u
                          : static_cast<size_t>(k / 256) * block_bytes(t);
}

inline uint16_t load_u16(const uint8_t* p) {
    return static_cast<uint16_t>(static_cast<uint16_t>(p[0]) |
                                (static_cast<uint16_t>(p[1]) << 8));
}

inline uint32_t load_u32(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

inline float half_float(uint16_t h) {
    return static_cast<float>(sycl::bit_cast<sycl::half>(h));
}

using ::b70::mac;

// Grid table of an I-quant type with a 4/8-value lookup grid (the B70_IQ_MOE_FAST kernels copy it to SLM).
template <uint32_t WType> struct IqGrid {
    using T = uint32_t;
    static constexpr int N = 0;
    static const T* global(const DeviceLut*) { return nullptr; }
};
template <> struct IqGrid<GGML_IQ2_XXS> {
    using T = uint64_t;
    static constexpr int N = 256;
    static const T* global(const DeviceLut* l) { return l->iq2xxs; }
};
template <> struct IqGrid<GGML_IQ2_XS> {
    using T = uint64_t;
    static constexpr int N = 512;
    static const T* global(const DeviceLut* l) { return l->iq2xs; }
};
template <> struct IqGrid<GGML_IQ2_S> {
    using T = uint64_t;
    static constexpr int N = 1024;
    static const T* global(const DeviceLut* l) { return l->iq2s; }
};
template <> struct IqGrid<GGML_IQ3_XXS> {
    using T = uint32_t;
    static constexpr int N = 256;
    static const T* global(const DeviceLut* l) { return l->iq3xxs; }
};
template <> struct IqGrid<GGML_IQ1_S> {
    using T = uint64_t;
    static constexpr int N = 2048;
    static const T* global(const DeviceLut* l) { return l->iq1s; }
};
template <> struct IqGrid<GGML_IQ1_M> {
    using T = uint64_t;
    static constexpr int N = 2048;
    static const T* global(const DeviceLut* l) { return l->iq1s; }
};

// ksigns_iq2xs[i] == i | parity(i) << 7: the eighth sign makes the number of negative signs even. Checked against
// the table for all 128 entries by the I-quant MoE gate.
inline uint8_t ksign_calc(uint32_t i) {
    return static_cast<uint8_t>(i | ((sycl::popcount(i) & 1u) << 7));
}

inline float iq1s_scale(const uint8_t* blk, uint16_t qh) {
    return half_float(load_u16(blk)) * static_cast<float>(2 * ((qh >> 12) & 7) + 1);
}

inline uint64_t iq1s_grid8(const uint8_t* blk, const uint64_t* gridt, int ib, int l, uint16_t qh) {
    const unsigned idx = blk[2 + 4 * ib + l] | (((qh >> (3 * l)) & 7u) << 8);
    return gridt[idx];
}

inline float iq1s_grid_value(uint64_t grid, int j, uint16_t qh) {
    const int8_t v = static_cast<int8_t>((grid >> (8 * j)) & 255u);
    return static_cast<float>(v) + ((qh & 0x8000u) ? -0.125f : 0.125f);
}

inline float iq1s_weight(const uint8_t* blk, const DeviceLut* lut, int r) {
    const int ib = r / 32;
    const uint16_t qh = load_u16(blk + 34 + 2 * ib);
    const uint64_t grid = iq1s_grid8(blk, lut->iq1s, ib, (r / 8) & 3, qh);
    return iq1s_scale(blk, qh) * iq1s_grid_value(grid, r & 7, qh);
}

// Wave-22Y: single-element decoders for launch_embed_lookup. The gguf.hpp ggml_elem expressions with the DeviceLut
// copies of the host tables, so each element equals dequant_row's bit for bit. r is the element of a 256-value block.
inline float iq1m_weight(const uint8_t* blk, const DeviceLut* lut, int r) {
    return ggml_elem::iq1_m(blk, r, lut->iq1s);
}
inline float iq2xxs_weight(const uint8_t* blk, const DeviceLut* lut, int r) {
    return ggml_elem::iq2_xxs(blk, r, lut->iq2xxs, lut->ksigns);
}
inline float iq2xs_weight(const uint8_t* blk, const DeviceLut* lut, int r) {
    return ggml_elem::iq2_xs(blk, r, lut->iq2xs, lut->ksigns);
}
inline float iq2s_weight(const uint8_t* blk, const DeviceLut* lut, int r) {
    return ggml_elem::iq2_s(blk, r, lut->iq2s);
}
inline float iq3xxs_weight(const uint8_t* blk, const DeviceLut* lut, int r) {
    return ggml_elem::iq3_xxs(blk, r, lut->iq3xxs, lut->ksigns);
}
inline float iq3s_weight(const uint8_t* blk, const DeviceLut* lut, int r) {
    return ggml_elem::iq3_s(blk, r, lut->iq3s);
}
// MXFP4 needs no table: element i (0..31) of a 17-byte block.
inline float mxfp4_weight(const uint8_t* blk, int i) {
    return ggml_elem::mxfp4(blk, i);
}

// Visit 16 weights owned by one lane. k is the absolute row element index.
// Visitor inlining keeps dense accumulators in registers and gives MoE a scalar path.
// gridt: the type's grid (IqGrid<WType>::global(lut) or an SLM copy); CSIGN computes ksigns instead of reading the
// table. Both choices give the same weights; the FP sequence is the same either way.
template <uint32_t WType, bool CSIGN, typename Visit>
inline void visit_block_g(const uint8_t* blk, const DeviceLut* lut, const typename IqGrid<WType>::T* gridt,
                          int k0, int lane, Visit&& visit) {
    auto ks = [&](uint32_t i) -> uint8_t {
        if constexpr (CSIGN) return ksign_calc(i);
        else return lut->ksigns[i];
    };
    (void)gridt;
    (void)ks;
    const int ib = lane >> 1;
    const int lh = lane & 1;
    const int lbase = lh * 2;

    if constexpr (WType == GGML_IQ2_XXS) {
        const float d = half_float(load_u16(blk));
        const uint32_t qv = load_u32(blk + 2 + ib * 8);
        const uint32_t sv = load_u32(blk + 6 + ib * 8);
        const float db = d * (0.5f + static_cast<float>(sv >> 28)) * 0.25f;
        #pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = lbase + ll;
            const uint64_t grid = gridt[(qv >> (8 * l)) & 255u];
            const uint8_t signs = ks((sv >> (7 * l)) & 127u);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float gv = static_cast<float>((grid >> (8 * j)) & 255u);
                const float w = db * gv * ((signs & (1u << j)) ? -1.0f : 1.0f);
                visit(k0 + ib * 32 + l * 8 + j, w);
            }
        }
    } else if constexpr (WType == GGML_IQ2_XS) {
        const float d = half_float(load_u16(blk));
        const uint8_t sc = blk[66 + ib];
        #pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = lbase + ll;
            const uint16_t qv = load_u16(blk + 2 + (ib * 4 + l) * 2);
            const uint64_t grid = gridt[qv & 511u];
            const uint8_t signs = ks(qv >> 9);
            const int sn = (l & 2) ? (sc >> 4) : (sc & 15);
            const float db = d * (0.5f + static_cast<float>(sn)) * 0.25f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float gv = static_cast<float>((grid >> (8 * j)) & 255u);
                const float w = db * gv * ((signs & (1u << j)) ? -1.0f : 1.0f);
                visit(k0 + ib * 32 + l * 8 + j, w);
            }
        }
    } else if constexpr (WType == GGML_IQ2_S) {
        const float d = half_float(load_u16(blk));
        const uint8_t sc = blk[74 + ib];
        const uint8_t qh = blk[66 + ib];
        #pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = lbase + ll;
            const uint32_t idx = static_cast<uint32_t>(blk[2 + ib * 4 + l]) |
                                 ((static_cast<uint32_t>(qh) << (8 - 2 * l)) & 0x300u);
            const uint64_t grid = gridt[idx];
            const uint8_t signs = blk[34 + ib * 4 + l];
            const int sn = (l & 2) ? (sc >> 4) : (sc & 15);
            const float db = d * (0.5f + static_cast<float>(sn)) * 0.25f;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const float gv = static_cast<float>((grid >> (8 * j)) & 255u);
                const float w = db * gv * ((signs & (1u << j)) ? -1.0f : 1.0f);
                visit(k0 + ib * 32 + l * 8 + j, w);
            }
        }
    } else if constexpr (WType == GGML_IQ3_XXS) {
        const float d = half_float(load_u16(blk));
        const uint32_t sv = load_u32(blk + 66 + ib * 4);
        const float db = d * (0.5f + static_cast<float>(sv >> 28)) * 0.5f;
        #pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = lbase + ll;
            const uint32_t g1 = gridt[blk[2 + ib * 8 + 2 * l]];
            const uint32_t g2 = gridt[blk[3 + ib * 8 + 2 * l]];
            const uint8_t signs = ks((sv >> (7 * l)) & 127u);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w1 = db * static_cast<float>((g1 >> (8 * j)) & 255u) *
                                 ((signs & (1u << j)) ? -1.0f : 1.0f);
                const float w2 = db * static_cast<float>((g2 >> (8 * j)) & 255u) *
                                 ((signs & (1u << (j + 4))) ? -1.0f : 1.0f);
                visit(k0 + ib * 32 + l * 8 + j, w1);
                visit(k0 + ib * 32 + l * 8 + 4 + j, w2);
            }
        }
    } else if constexpr (WType == GGML_IQ3_S) {
        const float d = half_float(load_u16(blk));
        const uint8_t sc = blk[106 + ib / 2];
        const int sn = (ib & 1) ? (sc >> 4) : (sc & 15);
        const float db = d * static_cast<float>(1 + 2 * sn);
        const uint8_t qh = blk[66 + ib];
        #pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = lbase + ll;
            const uint32_t i1 = static_cast<uint32_t>(blk[2 + ib * 8 + 2 * l]) |
                                ((static_cast<uint32_t>(qh) << (8 - 2 * l)) & 256u);
            const uint32_t i2 = static_cast<uint32_t>(blk[3 + ib * 8 + 2 * l]) |
                                ((static_cast<uint32_t>(qh) << (7 - 2 * l)) & 256u);
            const uint32_t g1 = lut->iq3s[i1];
            const uint32_t g2 = lut->iq3s[i2];
            const uint8_t signs = blk[74 + ib * 4 + l];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                const float w1 = db * static_cast<float>((g1 >> (8 * j)) & 255u) *
                                 ((signs & (1u << j)) ? -1.0f : 1.0f);
                const float w2 = db * static_cast<float>((g2 >> (8 * j)) & 255u) *
                                 ((signs & (1u << (j + 4))) ? -1.0f : 1.0f);
                visit(k0 + ib * 32 + l * 8 + j, w1);
                visit(k0 + ib * 32 + l * 8 + 4 + j, w2);
            }
        }
    } else if constexpr (WType == GGML_IQ1_S) {
        const uint16_t qh = load_u16(blk + 34 + 2 * ib);
        const float dl = iq1s_scale(blk, qh);
        #pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = lbase + ll;
            const uint64_t grid = iq1s_grid8(blk, gridt, ib, l, qh);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                visit(k0 + ib * 32 + l * 8 + j, dl * iq1s_grid_value(grid, j, qh));
            }
        }
    } else if constexpr (WType == GGML_IQ1_M) {
        const uint16_t sc0 = load_u16(blk + 48);
        const uint16_t sc1 = load_u16(blk + 50);
        const uint16_t sc2 = load_u16(blk + 52);
        const uint16_t sc3 = load_u16(blk + 54);
        const uint16_t dbits = static_cast<uint16_t>((sc0 >> 12) |
            ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u));
        const float d = half_float(dbits);
        const uint16_t sc = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
        const int shift = 6 * (ib & 1);
        const float dl1 = d * static_cast<float>(2 * ((sc >> shift) & 7) + 1);
        const float dl2 = d * static_cast<float>(2 * ((sc >> (shift + 3)) & 7) + 1);
        const uint8_t qh0 = blk[32 + ib * 2];
        const uint8_t qh1 = blk[33 + ib * 2];
        #pragma unroll
        for (int ll = 0; ll < 2; ++ll) {
            const int l = lbase + ll;
            const uint8_t q = blk[ib * 4 + l];
            const uint8_t qh = (l < 2) ? qh0 : qh1;
            const uint32_t idx = static_cast<uint32_t>(q) |
                ((l & 1) ? ((static_cast<uint32_t>(qh) << 4) & 0x700u)
                         : ((static_cast<uint32_t>(qh) << 8) & 0x700u));
            const bool neg = (l & 1) ? ((qh & 0x80u) != 0) : ((qh & 0x08u) != 0);
            const float delta = neg ? -0.125f : 0.125f;
            const float dl = (l < 2) ? dl1 : dl2;
            const uint64_t grid = gridt[idx];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int8_t gv = static_cast<int8_t>((grid >> (8 * j)) & 255u);
                visit(k0 + ib * 32 + l * 8 + j,
                      dl * (static_cast<float>(gv) + delta));
            }
        }
    } else if constexpr (WType == GGML_IQ4_XS) {
        const float d = half_float(load_u16(blk));
        const uint16_t sh = load_u16(blk + 2);
        const uint8_t sl = blk[4 + ib / 2];
        const int ls = ((sl >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
        const float db = d * static_cast<float>(ls - 32);
        #pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t q = blk[8 + ib * 16 + lh * 8 + j];
            visit(k0 + ib * 32 + lh * 8 + j,
                  db * static_cast<float>(lut->iq4nl[q & 15]));
            visit(k0 + ib * 32 + 16 + lh * 8 + j,
                  db * static_cast<float>(lut->iq4nl[q >> 4]));
        }
    }
}

template <uint32_t WType, typename Visit>
inline void visit_block(const uint8_t* blk, const DeviceLut* lut,
                        int k0, int lane, Visit&& visit) {
    visit_block_g<WType, false>(blk, lut, IqGrid<WType>::global(lut), k0, lane, visit);
}

// MoE hot path: one lane decodes one packed 4-value IQ3_S grid. Packed qs
// bytes are contiguous across the subgroup; a 32-weight scale is applied after
// four FMAs. Dense retains literal GGML dequantization for exact oracle checks.
inline uint32_t iq3s_index(const uint8_t* blk, int ib, int l, int second) {
    const uint32_t qh = blk[66 + ib];
    const uint32_t q = blk[2 + ib * 8 + 2 * l + second];
    return q | ((qh << (8 - 2 * l - second)) & 256u);
}

inline float iq3s_scale(const uint8_t* blk, int ib, float d) {
    const uint8_t sc = blk[106 + ib / 2];
    const int sn = (ib & 1) ? (sc >> 4) : (sc & 15);
    return d * static_cast<float>(1 + 2 * sn);
}

struct IQ3SRawGrid { uint32_t grid, signs; float db; };
struct IQ3SFloatGrid { sycl::float4 grid; float db; };

inline IQ3SRawGrid load_iq3s_raw(const uint8_t* blk, const uint32_t* grid,
                                 int ib, int l, int second, float d) {
    return {grid[iq3s_index(blk, ib, l, second)], blk[74 + ib * 4 + l],
            iq3s_scale(blk, ib, d)};
}

template <bool COMPACT>
inline IQ3SFloatGrid load_iq3s_float(const uint8_t* blk, const DeviceLut* lut,
                                     int ib, int l, int second, float d) {
    const uint32_t ix = iq3s_index(blk, ib, l, second);
    const uint32_t signs = (blk[74 + ib * 4 + l] >> (second * 4)) & 15u;
    if constexpr (COMPACT) {
        const float* fp = lut->iq3s_positive + ix * 4;
        auto signed_at = [&](int j) {
            const uint32_t sign = (signs & (1u << j)) ? 0x80000000u : 0u;
            return sycl::bit_cast<float>(sycl::bit_cast<uint32_t>(fp[j]) ^ sign);
        };
        return {sycl::float4(signed_at(0), signed_at(1), signed_at(2), signed_at(3)),
                iq3s_scale(blk, ib, d)};
    } else {
        const float* fp = lut->iq3s_float + (signs * 512 + ix) * 4;
        return {sycl::float4(fp[0], fp[1], fp[2], fp[3]), iq3s_scale(blk, ib, d)};
    }
}

// Fill one packed 16-weight DPAS B tile and return its FP32 scale.
// step 0 covers l=0,1 and step 1 covers l=2,3 within one 32-weight iblock.
// Every packed field is byte-assembled; odd-sized GGUF rows need no pointer casts.
template <uint32_t WType, typename ElemT>
inline float load_iquant_xmx_tile(const uint8_t* blk, const DeviceLut* lut,
                                  int ib, int step, ElemT (&bv)[16]) {
    static_assert(WType == GGML_IQ1_S || WType == GGML_IQ1_M || WType == GGML_IQ2_XXS ||
                  WType == GGML_IQ2_XS || WType == GGML_IQ2_S ||
                  WType == GGML_IQ3_XXS);
    if constexpr (WType == GGML_IQ1_S) {
        const uint16_t qh = load_u16(blk + 34 + 2 * ib);
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const uint64_t grid = iq1s_grid8(blk, lut->iq1s, ib, 2 * step + g, qh);
            #pragma unroll
            for (int j = 0; j < 8; ++j)
                bv[8 * g + j] = static_cast<ElemT>(iq1s_grid_value(grid, j, qh));
        }
        return iq1s_scale(blk, qh);
    } else if constexpr (WType == GGML_IQ2_XXS) {
        const float d = half_float(load_u16(blk));
        const uint32_t qv = load_u32(blk + 2 + ib * 8);
        const uint32_t sv = load_u32(blk + 6 + ib * 8);
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int l = step * 2 + g;
            const uint64_t grid = lut->iq2xxs[(qv >> (8 * l)) & 255u];
            const uint8_t signs = lut->ksigns[(sv >> (7 * l)) & 127u];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int v = static_cast<int>((grid >> (8 * j)) & 255u);
                if (signs & (1u << j)) v = -v;
                bv[g * 8 + j] = static_cast<ElemT>(v);
            }
        }
        return d * (0.5f + static_cast<float>(sv >> 28)) * 0.25f;
    } else if constexpr (WType == GGML_IQ2_XS) {
        const float d = half_float(load_u16(blk));
        const uint8_t sc = blk[66 + ib];
        const int sn = step ? (sc >> 4) : (sc & 15);
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int l = step * 2 + g;
            const uint16_t qv = load_u16(blk + 2 + (ib * 4 + l) * 2);
            const uint64_t grid = lut->iq2xs[qv & 511u];
            const uint8_t signs = lut->ksigns[qv >> 9];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int v = static_cast<int>((grid >> (8 * j)) & 255u);
                if (signs & (1u << j)) v = -v;
                bv[g * 8 + j] = static_cast<ElemT>(v);
            }
        }
        return d * (0.5f + static_cast<float>(sn)) * 0.25f;
    } else if constexpr (WType == GGML_IQ2_S) {
        const float d = half_float(load_u16(blk));
        const uint8_t sc = blk[74 + ib];
        const uint8_t qh = blk[66 + ib];
        const int sn = step ? (sc >> 4) : (sc & 15);
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int l = step * 2 + g;
            const uint32_t idx = static_cast<uint32_t>(blk[2 + ib * 4 + l]) |
                                 ((static_cast<uint32_t>(qh) << (8 - 2 * l)) & 0x300u);
            const uint64_t grid = lut->iq2s[idx];
            const uint8_t signs = blk[34 + ib * 4 + l];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int v = static_cast<int>((grid >> (8 * j)) & 255u);
                if (signs & (1u << j)) v = -v;
                bv[g * 8 + j] = static_cast<ElemT>(v);
            }
        }
        return d * (0.5f + static_cast<float>(sn)) * 0.25f;
    } else if constexpr (WType == GGML_IQ3_XXS) {
        const float d = half_float(load_u16(blk));
        const uint32_t sv = load_u32(blk + 66 + ib * 4);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int l = step * 2 + (q >> 1);
            const int second = q & 1;
            const uint32_t grid = lut->iq3xxs[blk[2 + ib * 8 + q + step * 4]];
            const uint8_t signs = lut->ksigns[(sv >> (7 * l)) & 127u];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int v = static_cast<int>((grid >> (8 * j)) & 255u);
                if (signs & (1u << (second * 4 + j))) v = -v;
                bv[q * 4 + j] = static_cast<ElemT>(v);
            }
        }
        return d * (0.5f + static_cast<float>(sv >> 28)) * 0.5f;
    } else {
        const uint16_t sc0 = load_u16(blk + 48);
        const uint16_t sc1 = load_u16(blk + 50);
        const uint16_t sc2 = load_u16(blk + 52);
        const uint16_t sc3 = load_u16(blk + 54);
        const uint16_t dbits = static_cast<uint16_t>((sc0 >> 12) |
            ((sc1 >> 8) & 0x00f0u) | ((sc2 >> 4) & 0x0f00u) | (sc3 & 0xf000u));
        const float diq1 = half_float(dbits);
        const uint16_t sc = (ib < 2) ? sc0 : ((ib < 4) ? sc1 : ((ib < 6) ? sc2 : sc3));
        const int shift = 6 * (ib & 1) + 3 * step;
        const float db = diq1 * static_cast<float>(2 * ((sc >> shift) & 7) + 1);
        const uint8_t qh0 = blk[32 + ib * 2];
        const uint8_t qh1 = blk[33 + ib * 2];
        #pragma unroll
        for (int g = 0; g < 2; ++g) {
            const int l = step * 2 + g;
            const uint8_t q = blk[ib * 4 + l];
            const uint8_t qh = step ? qh1 : qh0;
            const uint32_t idx = static_cast<uint32_t>(q) |
                ((l & 1) ? ((static_cast<uint32_t>(qh) << 4) & 0x700u)
                         : ((static_cast<uint32_t>(qh) << 8) & 0x700u));
            const bool neg = (l & 1) ? ((qh & 0x80u) != 0) : ((qh & 0x08u) != 0);
            const float delta = neg ? -0.125f : 0.125f;
            const uint64_t grid = lut->iq1s[idx];
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int gv = static_cast<int>(static_cast<int8_t>((grid >> (8 * j)) & 255u));
                bv[g * 8 + j] = static_cast<ElemT>(static_cast<float>(gv) + delta);
            }
        }
        return db;
    }
}

template <uint32_t WType>
inline void accumulate_moe_block(const uint8_t* blk, const DeviceLut* lut,
                                 const float* x, int k0, int lane, float& acc) {
    auto visit = [&](int k, float w) { acc = mac(acc, w, x[k]); };
    visit_block<WType>(blk, lut, k0, lane, visit);
}

// grid: lut->iq3s (global) or a work-group SLM copy of it; the arithmetic is the same either way.
inline void accumulate_iq3s_pair_raw(const uint8_t* gb, const uint8_t* ub,
                                     const uint32_t* grid, const float* x, int k0,
                                     int lane, float& ag, float& au) {
    const int r = lane & 7, half = lane >> 3, l = r >> 1, second = r & 1;
    const float dg = half_float(load_u16(gb));
    const float du = half_float(load_u16(ub));
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int ib = 2 * p + half;
        const IQ3SRawGrid g = load_iq3s_raw(gb, grid, ib, l, second, dg);
        const IQ3SRawGrid u = load_iq3s_raw(ub, grid, ib, l, second, du);
        const int kb = k0 + ib * 32 + l * 8 + second * 4;
        float rg = 0.0f, ru = 0.0f;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float xv = x[kb + j];
            const int gv = static_cast<int>((g.grid >> (8 * j)) & 255u);
            const int uv = static_cast<int>((u.grid >> (8 * j)) & 255u);
            const int gs = (g.signs & (1u << (second * 4 + j))) ? -gv : gv;
            const int us = (u.signs & (1u << (second * 4 + j))) ? -uv : uv;
            rg = mac(rg, static_cast<float>(gs), xv);
            ru = mac(ru, static_cast<float>(us), xv);
        }
        ag = mac(ag, g.db, rg);
        au = mac(au, u.db, ru);
    }
}

template <bool COMPACT>
inline void accumulate_iq3s_pair_float(const uint8_t* gb, const uint8_t* ub,
                                       const DeviceLut* lut, const float* x, int k0,
                                       int lane, float& ag, float& au) {
    const int r = lane & 7, half = lane >> 3, l = r >> 1, second = r & 1;
    const float dg = half_float(load_u16(gb));
    const float du = half_float(load_u16(ub));
    #pragma unroll
    for (int p = 0; p < 4; ++p) {
        const int ib = 2 * p + half;
        const IQ3SFloatGrid g = load_iq3s_float<COMPACT>(gb, lut, ib, l, second, dg);
        const IQ3SFloatGrid u = load_iq3s_float<COMPACT>(ub, lut, ib, l, second, du);
        const int kb = k0 + ib * 32 + l * 8 + second * 4;
        const float x0 = x[kb], x1 = x[kb + 1], x2 = x[kb + 2], x3 = x[kb + 3];
        float rg = mac(0.0f, g.grid.x(), x0);
        float ru = mac(0.0f, u.grid.x(), x0);
        rg = mac(rg, g.grid.y(), x1); ru = mac(ru, u.grid.y(), x1);
        rg = mac(rg, g.grid.z(), x2); ru = mac(ru, u.grid.z(), x2);
        rg = mac(rg, g.grid.w(), x3); ru = mac(ru, u.grid.w(), x3);
        ag = mac(ag, g.db, rg);
        au = mac(au, u.db, ru);
    }
}

inline float q20_lane(const uint8_t* wrow, const float* x, int K, int lane, float acc = 0.0f) {
    for (int b = 0; b < K / 64; ++b) {
        const uint8_t* blk = wrow + static_cast<size_t>(b) * 18u;
        const float d = half_float(load_u16(blk));
        const int j0 = lane * 4;
        const uint8_t qv = blk[2 + (j0 >> 2)];
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int q = (qv >> (j * 2)) & 3;
            acc = mac(acc, static_cast<float>(q - 1) * d, x[b * 64 + j0 + j]);
        }
    }
    return acc;
}

struct Q20Props {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};

struct Q20GemmKernel : Q20Props {
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* bias;
    size_t rb, jobs;
    int N, K, M;
    bool add_to_y;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t job = static_cast<size_t>(it.get_group(0)) * WG_SG + sg.get_group_linear_id();
        if (job >= jobs) return;
        const int row = static_cast<int>(job % static_cast<size_t>(N));
        const int m0 = static_cast<int>(job / static_cast<size_t>(N)) * DENSE_MTILE;
        const int active = sycl::min(DENSE_MTILE, M - m0);
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const uint8_t* wrow = W + static_cast<size_t>(row) * rb;
        float acc[DENSE_MTILE] = {};
        for (int m = 0; m < active; ++m)
            acc[m] = q20_lane(wrow, X + static_cast<size_t>(m0 + m) * K, K, lane);
        for (int m = 0; m < active; ++m) {
            const float sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
            if (lane == 0) {
                float v = sum;
                if (bias) v += bias[row];
                float& dst = Y[static_cast<size_t>(m0 + m) * N + row];
                if (add_to_y) dst += v;
                else dst = v;
            }
        }
    }
};

template <bool USE_GEGLU>
struct Q20GateUpKernel : Q20Props {
    const uint8_t* Wg;
    const uint8_t* Wu;
    const float* X;
    const int32_t* ids;
    float* out;
    size_t rb, ebg, ebu, jobs;
    int jpm, top_k, FF, K, elo, ehi;
    static float act(float g, float u) {
        if constexpr (USE_GEGLU) {
            constexpr float c = 0.7978845608028654f;
            return 0.5f * g * (1.0f + sycl::tanh(c * (g + 0.044715f * g * g * g))) * u;
        }
        return g / (1.0f + sycl::exp(-g)) * u;
    }
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t job = static_cast<size_t>(it.get_group(0)) * WG_SG + sg.get_group_linear_id();
        if (job >= jobs) return;
        const int ff = static_cast<int>(job % static_cast<size_t>(jpm));
        const size_t mk = job / static_cast<size_t>(jpm);
        const int m = static_cast<int>(mk / static_cast<size_t>(top_k));
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const int eid = ids[mk];
        if (eid < elo || eid >= ehi) {
            if (lane == 0) out[mk * static_cast<size_t>(FF) + ff] = 0.0f;
            return;
        }
        const size_t le = static_cast<size_t>(eid - elo);
        const uint8_t* g = Wg + le * ebg + static_cast<size_t>(ff) * rb;
        const uint8_t* u = Wu ? Wu + le * ebu + static_cast<size_t>(ff) * rb
                              : Wg + le * ebg + (static_cast<size_t>(FF) + ff) * rb;
        const float* x = X + static_cast<size_t>(m) * K;
        const float gv = sycl::reduce_over_group(sg, q20_lane(g, x, K, lane), sycl::plus<float>());
        const float uv = sycl::reduce_over_group(sg, q20_lane(u, x, K, lane), sycl::plus<float>());
        if (lane == 0) out[mk * static_cast<size_t>(FF) + ff] = act(gv, uv);
    }
};

struct Q20DownKernel : Q20Props {
    const uint8_t* W;
    const float* act;
    const int32_t* ids;
    const float* wts;
    float* out;
    size_t rb, eb, jobs;
    int top_k, E, FF, elo, ehi;
    bool add;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t job = static_cast<size_t>(it.get_group(0)) * WG_SG + sg.get_group_linear_id();
        if (job >= jobs) return;
        const int row = static_cast<int>(job % static_cast<size_t>(E));
        const int m = static_cast<int>(job / static_cast<size_t>(E));
        const int lane = static_cast<int>(sg.get_local_linear_id());
        float sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            const size_t mk = static_cast<size_t>(m) * top_k + k;
            const int eid = ids[mk];
            if (eid < elo || eid >= ehi) continue;
            const uint8_t* w = W + static_cast<size_t>(eid - elo) * eb + static_cast<size_t>(row) * rb;
            const float dot = sycl::reduce_over_group(
                sg, q20_lane(w, act + mk * static_cast<size_t>(FF), FF, lane), sycl::plus<float>());
            if (lane == 0) sum = mac(sum, wts[mk], dot);
        }
        if (lane == 0) {
            float& dst = out[static_cast<size_t>(m) * E + row];
            if (add) dst += sum;
            else dst = sum;
        }
    }
};

template <uint32_t WType>
struct GemmKernel {
    const uint8_t* W;
    const float* X;
    float* Y;
    const float* bias;
    const DeviceLut* lut;
    size_t rb;
    size_t jobs;
    int N, K, M;
    bool add_to_y;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t job = static_cast<size_t>(it.get_group(0)) * WG_SG + sg.get_group_linear_id();
        if (job >= jobs) return;
        const int row = static_cast<int>(job % static_cast<size_t>(N));
        const int mt = static_cast<int>(job / static_cast<size_t>(N));
        const int m0 = mt * DENSE_MTILE;
        const int active = sycl::min(DENSE_MTILE, M - m0);
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const uint8_t* wrow = W + static_cast<size_t>(row) * rb;
        const float* x = X + static_cast<size_t>(m0) * static_cast<size_t>(K);
        float acc[DENSE_MTILE] = {};
        auto visit = [&](int k, float w) {
            #pragma unroll
            for (int m = 0; m < DENSE_MTILE; ++m) {
                if (m < active) acc[m] = mac(acc[m], w, x[static_cast<size_t>(m) * K + k]);
            }
        };
        for (int b = 0; b < K / 256; ++b) {
            visit_block<WType>(wrow + static_cast<size_t>(b) * block_bytes(WType),
                               lut, b * 256, lane, visit);
        }
        #pragma unroll
        for (int m = 0; m < DENSE_MTILE; ++m) {
            if (m < active) {
                const float sum = sycl::reduce_over_group(sg, acc[m], sycl::plus<float>());
                if (lane == 0) {
                    float v = sum;
                    if (bias) v += bias[row];
                    float& dst = Y[static_cast<size_t>(m0 + m) * N + row];
                    if (add_to_y) dst += v;
                    else dst = v;
                }
            }
        }
    }
};

// IQ3S_FAST (IQ3_S only, B70_IQ3S_MOE_FAST, default on): the 2 KiB grid is copied to SLM once per work-group
// and the block loop is unrolled by 2. Every lane runs the same loads and the same FP sequence, so the
// output is bit-identical; the per-lane grid gathers from global memory were L1-gather bound.
template <uint32_t WType, bool USE_GEGLU, bool IQ3S_FAST = false, bool SKIP_NONLOCAL_SLM = false>
struct GateUpKernel {
    static constexpr int R = (WType == GGML_IQ3_S) ? 2 : 1;
    static constexpr bool kSlmGrid = WType == GGML_IQ3_S && IQ3S_FAST;
    const uint8_t* W_gate;
    const uint8_t* W_up;
    const float* X;
    const int32_t* exp_ids;
    float* out;
    const DeviceLut* lut;
    size_t rb, exp_bytes_gate, exp_bytes_up;
    size_t jobs;
    int jobs_per_mk, top_k, FF, K, exp_lo, exp_hi;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    static float act_mul(float gv, float uv) {
        if constexpr (USE_GEGLU) {
            constexpr float c = 0.7978845608028654f;
            return 0.5f * gv * (1.0f + sycl::tanh(c * (gv + 0.044715f * gv * gv * gv))) * uv;
        }
        return gv / (1.0f + sycl::exp(-gv)) * uv;
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t job = static_cast<size_t>(it.get_group(0)) * WG_SG + sg.get_group_linear_id();
        const uint32_t* grid = lut->iq3s;
        if constexpr (kSlmGrid) {
            if constexpr (SKIP_NONLOCAL_SLM) {
                // gate_typed only enables this for whole groups per route and 32-bit job indices.
                // The expert test is group-uniform: every work-item returns or reaches the barrier.
                const size_t wg_job0 = static_cast<size_t>(it.get_group(0)) * WG_SG;
                if (wg_job0 < jobs) {
                    const uint32_t j0 = static_cast<uint32_t>(wg_job0);
                    const uint32_t jpm = static_cast<uint32_t>(jobs_per_mk);
                    const uint32_t mk_wg = j0 / jpm;
                    const int eid_wg = exp_ids[mk_wg];
                    if (eid_wg < exp_lo || eid_wg >= exp_hi) {
                        const int local_id = static_cast<int>(it.get_local_linear_id());
                        if (local_id < WG_SG * R) {
                            const int ff = static_cast<int>(j0 % jpm) * R + local_id;
                            if (ff < FF) out[static_cast<size_t>(mk_wg) * static_cast<size_t>(FF) + static_cast<size_t>(ff)] = 0.0f;
                        }
                        return;
                    }
                }
            }
            auto* sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<uint32_t[512]>(it.get_group());
            for (int i = static_cast<int>(it.get_local_linear_id()); i < 512; i += WG_SG * SG) sm[i] = lut->iq3s[i];
            sycl::group_barrier(it.get_group());
            grid = sm;
        }
        if (job >= jobs) return;
        const int ff0 = static_cast<int>(job % static_cast<size_t>(jobs_per_mk)) * R;
        const size_t mk = job / static_cast<size_t>(jobs_per_mk);
        const size_t m = mk / static_cast<size_t>(top_k);
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t out_base = mk * static_cast<size_t>(FF) + static_cast<size_t>(ff0);
        if (const int eid = exp_ids[mk]; eid < exp_lo || eid >= exp_hi) {
            if (lane == 0) {
                #pragma unroll
                for (int r = 0; r < R; ++r) if (ff0 + r < FF) out[out_base + r] = 0.0f;
            }
            return;
        } else {
            const size_t le = static_cast<size_t>(eid - exp_lo);
            const uint8_t* g0 = W_gate + le * exp_bytes_gate + static_cast<size_t>(ff0) * rb;
            const uint8_t* u0 = W_up
                ? W_up + le * exp_bytes_up + static_cast<size_t>(ff0) * rb
                : W_gate + le * exp_bytes_gate + (static_cast<size_t>(FF) + static_cast<size_t>(ff0)) * rb;
            const float* x = X + m * static_cast<size_t>(K);
            if constexpr (WType == GGML_IQ3_S) {
                const int ff1 = sycl::min(ff0 + 1, FF - 1);
                const uint8_t* g1 = W_gate + le * exp_bytes_gate + static_cast<size_t>(ff1) * rb;
                const uint8_t* u1 = W_up
                    ? W_up + le * exp_bytes_up + static_cast<size_t>(ff1) * rb
                    : W_gate + le * exp_bytes_gate + (static_cast<size_t>(FF) + static_cast<size_t>(ff1)) * rb;
                float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
                constexpr int kUnroll = kSlmGrid ? 2 : 1;
                #pragma unroll kUnroll
                for (int b = 0; b < K / 256; ++b) {
                    const size_t off = static_cast<size_t>(b) * block_bytes(WType);
                    accumulate_iq3s_pair_raw(g0 + off, u0 + off, grid, x, b * 256, lane, ag0, au0);
                    accumulate_iq3s_pair_raw(g1 + off, u1 + off, grid, x, b * 256, lane, ag1, au1);
                }
                const float gv0 = sycl::reduce_over_group(sg, ag0, sycl::plus<float>());
                const float uv0 = sycl::reduce_over_group(sg, au0, sycl::plus<float>());
                const float gv1 = sycl::reduce_over_group(sg, ag1, sycl::plus<float>());
                const float uv1 = sycl::reduce_over_group(sg, au1, sycl::plus<float>());
                if (lane == 0) {
                    out[out_base] = act_mul(gv0, uv0);
                    if (ff0 + 1 < FF) out[out_base + 1] = act_mul(gv1, uv1);
                }
            } else {
                float ag = 0.0f, au = 0.0f;
                for (int b = 0; b < K / 256; ++b) {
                    const size_t off = static_cast<size_t>(b) * block_bytes(WType);
                    accumulate_moe_block<WType>(g0 + off, lut, x, b * 256, lane, ag);
                    accumulate_moe_block<WType>(u0 + off, lut, x, b * 256, lane, au);
                }
                const float gv = sycl::reduce_over_group(sg, ag, sycl::plus<float>());
                const float uv = sycl::reduce_over_group(sg, au, sycl::plus<float>());
                if (lane == 0) out[out_base] = act_mul(gv, uv);
                (void)grid;
            }
        }
    }
};

template <uint32_t WType, bool IQ3S_COMPACT = false>
struct DownKernel {
    static constexpr int R = (WType == GGML_IQ3_S) ? 2 : 1;
    const uint8_t* W;
    const float* act;
    const int32_t* exp_ids;
    const float* exp_wts;
    float* out;
    const DeviceLut* lut;
    size_t rb, exp_bytes;
    size_t jobs;
    int jobs_per_m, top_k, E, FF, exp_lo, exp_hi;
    bool add_to_out;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const size_t job = static_cast<size_t>(it.get_group(0)) * WG_SG + sg.get_group_linear_id();
        if (job >= jobs) return;
        const int row0 = static_cast<int>(job % static_cast<size_t>(jobs_per_m)) * R;
        const int m = static_cast<int>(job / static_cast<size_t>(jobs_per_m));
        const int row1 = sycl::min(row0 + 1, E - 1);
        const int lane = static_cast<int>(sg.get_local_linear_id());
        float sum0 = 0.0f, sum1 = 0.0f;
        for (int ki = 0; ki < top_k; ++ki) {
            const size_t mk = static_cast<size_t>(m) * static_cast<size_t>(top_k) + static_cast<size_t>(ki);
            const int eid = exp_ids[mk];
            // Expert range is checked before exp_wts, activations, or weight loads.
            if (eid < exp_lo || eid >= exp_hi) continue;
            const float wt = exp_wts[mk];
            const float* x = act + mk * static_cast<size_t>(FF);
            const uint8_t* w0 = W + static_cast<size_t>(eid - exp_lo) * exp_bytes +
                                static_cast<size_t>(row0) * rb;
            if constexpr (WType == GGML_IQ3_S) {
                const uint8_t* w1 = W + static_cast<size_t>(eid - exp_lo) * exp_bytes +
                                    static_cast<size_t>(row1) * rb;
                float a0 = 0.0f, a1 = 0.0f;
                for (int b = 0; b < FF / 256; ++b) {
                    const size_t off = static_cast<size_t>(b) * block_bytes(WType);
                    accumulate_iq3s_pair_float<IQ3S_COMPACT>(w0 + off, w1 + off, lut, x, b * 256, lane, a0, a1);
                }
                const float dot0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>());
                const float dot1 = sycl::reduce_over_group(sg, a1, sycl::plus<float>());
                if (lane == 0) {
                    sum0 = mac(sum0, wt, dot0);
                    sum1 = mac(sum1, wt, dot1);
                }
            } else {
                float a0 = 0.0f;
                for (int b = 0; b < FF / 256; ++b) {
                    accumulate_moe_block<WType>(w0 + static_cast<size_t>(b) * block_bytes(WType),
                                                lut, x, b * 256, lane, a0);
                }
                const float dot0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>());
                if (lane == 0) sum0 = mac(sum0, wt, dot0);
            }
        }
        if (lane == 0) {
            float* dst = out + static_cast<size_t>(m) * E;
            if (add_to_out) {
                dst[row0] += sum0;
                if constexpr (R == 2) if (row0 + 1 < E) dst[row0 + 1] += sum1;
            } else {
                dst[row0] = sum0;
                if constexpr (R == 2) if (row0 + 1 < E) dst[row0 + 1] = sum1;
            }
        }
    }
};

// IQ3_S down with the top_k experts spread over the work-group's sub-groups (B70_IQ3S_MOE_FAST, default on).
// Sub-group s computes the per-expert dot products of experts s, s + WG_SG, ... for kRows output rows with exactly
// the lanes and FP sequence DownKernel uses (accumulate_iq3s_pair_float, then reduce_over_group), lane 0 parks them
// in SLM, and after one barrier lanes 0..kRows-1 of sub-group 0 fold them per row in expert order with the mac
// chain DownKernel's lane 0 runs. Same skipped experts, same order: bit-identical, with 8x the parallelism over the
// expert loop. It reads the compact table for every M (DownKernel uses it for M = 1 only); the values equal the full
// table's because every IQ3_S grid magnitude is nonzero (see host_lut). top_k above kMaxTopK keeps DownKernel.
// KR (Wave-8Y): output rows per work-group. It only partitions rows; each row's dot products and fold are the same
// for any KR, so the output bits do not depend on it. down_typed uses 8 for odd M >= 3 (B70_IQ3S_DOWN_ODD8, default
// on): M * E / 16 work-groups leave half a wave idle at odd M, and 8 rows fill it (card 5, M = 3/5/7: 1.17x, 1.09x,
// 1.05x); 16 stays faster for M = 1 and even M.
template <int KR>
struct DownIq3sKernelT {
    static constexpr int kRows = KR;
    static_assert(KR >= 2 && KR <= 16 && KR % 2 == 0);
    static constexpr int kMaxTopK = 16;
    const uint8_t* W;
    const float* act;
    const int32_t* exp_ids;
    const float* exp_wts;
    float* out;
    const DeviceLut* lut;
    size_t rb, exp_bytes;
    int groups_per_m, top_k, E, FF, exp_lo, exp_hi;
    bool add_to_out;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int s = static_cast<int>(sg.get_group_linear_id());
        const int lane = static_cast<int>(sg.get_local_linear_id());
        // size_t group id: M * groups_per_m may exceed INT_MAX before m / r0 are narrowed.
        const size_t g = it.get_group(0);
        const size_t gpm = static_cast<size_t>(groups_per_m);
        const int m = static_cast<int>(g / gpm);
        const int r0 = static_cast<int>(g % gpm) * kRows;
        auto* dots = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[kMaxTopK * kRows]>(it.get_group());
        for (int ki = s; ki < top_k; ki += WG_SG) {
            const size_t mk = static_cast<size_t>(m) * static_cast<size_t>(top_k) + static_cast<size_t>(ki);
            const int eid = exp_ids[mk];
            if (eid < exp_lo || eid >= exp_hi) continue;
            const float* x = act + mk * static_cast<size_t>(FF);
            const uint8_t* we = W + static_cast<size_t>(eid - exp_lo) * exp_bytes;
            #pragma unroll
            for (int rp = 0; rp < kRows; rp += 2) {
                const uint8_t* w0 = we + static_cast<size_t>(sycl::min(r0 + rp, E - 1)) * rb;
                const uint8_t* w1 = we + static_cast<size_t>(sycl::min(r0 + rp + 1, E - 1)) * rb;
                float a0 = 0.0f, a1 = 0.0f;
                for (int b = 0; b < FF / 256; ++b) {
                    const size_t off = static_cast<size_t>(b) * block_bytes(GGML_IQ3_S);
                    accumulate_iq3s_pair_float<true>(w0 + off, w1 + off, lut, x, b * 256, lane, a0, a1);
                }
                const float d0 = sycl::reduce_over_group(sg, a0, sycl::plus<float>());
                const float d1 = sycl::reduce_over_group(sg, a1, sycl::plus<float>());
                if (lane == 0) {
                    dots[ki * kRows + rp] = d0;
                    dots[ki * kRows + rp + 1] = d1;
                }
            }
        }
        sycl::group_barrier(it.get_group());
        if (s == 0 && lane < kRows && r0 + lane < E) {
            float sum = 0.0f;
            for (int ki = 0; ki < top_k; ++ki) {
                const size_t mk = static_cast<size_t>(m) * static_cast<size_t>(top_k) + static_cast<size_t>(ki);
                const int eid = exp_ids[mk];
                if (eid < exp_lo || eid >= exp_hi) continue;
                sum = mac(sum, exp_wts[mk], dots[ki * kRows + lane]);
            }
            float& dst = out[static_cast<size_t>(m) * static_cast<size_t>(E) + static_cast<size_t>(r0 + lane)];
            if (add_to_out) dst += sum;
            else dst = sum;
        }
    }
};

using DownIq3sKernel = DownIq3sKernelT<16>;

// Wave-8Y: B70_IQ3S_MOE_FAST=0 keeps the original IQ3_S MoE kernels (same output bits either way).
// B70_IQ_MOE_FAST (default on): MoE kernels for IQ3_XXS, IQ2_XXS, IQ2_XS and IQ2_S experts. Every lane runs the
// FP sequence of GateUpKernel / DownKernel for each of its rows (visit_block's weights in visit_block's order, the
// same mac chains, the same reduce_over_group), so the output is bit-identical. What changes: the grid is copied to
// SLM once per work-group (the per-lane grid gathers from global memory were the bottleneck), ksigns is computed
// (ksign_calc), and a sub-group handles R = 2 rows (gate/up always; down for M = 1 or even M, where R = 2 does not
// leave half a wave idle). Kernel time vs the original kernels (card 5, cold random experts, M = 1..8): gate/up
// IQ3_XXS +15-22%, IQ2_XXS +18-20%, IQ2_XS +25-27%, IQ2_S +2-4%; down IQ3_XXS +5-20%, IQ2_XXS +8-27%, IQ2_XS +10-34%.
template <uint32_t WType>
inline constexpr bool kIqMoeFast = WType == GGML_IQ3_XXS || WType == GGML_IQ2_XXS ||
                                   WType == GGML_IQ2_XS || WType == GGML_IQ2_S;
// IQ2_S down keeps DownKernel: the SLM copy of its 8 KiB grid costs what the faster lookups save at M = 1 and 3.
template <uint32_t WType>
inline constexpr bool kIqMoeFastDown = kIqMoeFast<WType> && WType != GGML_IQ2_S;

template <uint32_t WType>
inline const typename IqGrid<WType>::T* iq_grid_slm(sycl::nd_item<1> it, const DeviceLut* lut) {
    using GT = typename IqGrid<WType>::T;
    auto* sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<GT[IqGrid<WType>::N]>(it.get_group());
    const GT* g = IqGrid<WType>::global(lut);
    for (int i = static_cast<int>(it.get_local_linear_id()); i < IqGrid<WType>::N; i += WG_SG * SG) sm[i] = g[i];
    sycl::group_barrier(it.get_group());
    return sm;
}

template <uint32_t WType>
inline void accumulate_moe_block_g(const uint8_t* blk, const DeviceLut* lut, const typename IqGrid<WType>::T* gridt,
                                   const float* x, int k0, int lane, float& acc) {
    auto visit = [&](int k, float w) { acc = mac(acc, w, x[k]); };
    visit_block_g<WType, WType != GGML_IQ2_S>(blk, lut, gridt, k0, lane, visit);
}

// UN (Wave-8Y, B70_IQ_MOE_UNROLL, default on): block-loop unroll. Each row keeps its own accumulator and visit
// order, so the output bits do not depend on it. Card 5, M = 1..8 (iq3s/iq_dec.cpp): IQ3_XXS x2 1.04-1.07x,
// IQ2_XS x4 1.10-1.14x, IQ2_S x4 1.04-1.05x; IQ2_XXS gains nothing and keeps 1.
template <uint32_t WType>
inline constexpr int kIqMoeGuUnroll = WType == GGML_IQ3_XXS ? 2 : (WType == GGML_IQ2_XS || WType == GGML_IQ2_S) ? 4 : 1;

template <uint32_t WType, bool USE_GEGLU, int UN = 1>
struct GateUpIqKernel {
    static_assert(kIqMoeFast<WType>);
    static constexpr int R = 2;
    const uint8_t* W_gate;
    const uint8_t* W_up;
    const float* X;
    const int32_t* exp_ids;
    float* out;
    const DeviceLut* lut;
    size_t rb, exp_bytes_gate, exp_bytes_up;
    size_t jobs;
    int jobs_per_mk, top_k, FF, K, exp_lo, exp_hi;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        // Before any early return: every work-item of the group reaches the barrier.
        const auto* gridt = iq_grid_slm<WType>(it, lut);
        const auto sg = it.get_sub_group();
        const size_t job = static_cast<size_t>(it.get_group(0)) * WG_SG + sg.get_group_linear_id();
        if (job >= jobs) return;
        const int ff0 = static_cast<int>(job % static_cast<size_t>(jobs_per_mk)) * R;
        const size_t mk = job / static_cast<size_t>(jobs_per_mk);
        const size_t m = mk / static_cast<size_t>(top_k);
        const int lane = static_cast<int>(sg.get_local_linear_id());
        const size_t out_base = mk * static_cast<size_t>(FF) + static_cast<size_t>(ff0);
        const int eid = exp_ids[mk];
        if (eid < exp_lo || eid >= exp_hi) {
            if (lane == 0) {
                #pragma unroll
                for (int r = 0; r < R; ++r) if (ff0 + r < FF) out[out_base + r] = 0.0f;
            }
            return;
        }
        const size_t le = static_cast<size_t>(eid - exp_lo);
        const uint8_t* g[R];
        const uint8_t* u[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t ff = static_cast<size_t>(sycl::min(ff0 + r, FF - 1));
            g[r] = W_gate + le * exp_bytes_gate + ff * rb;
            u[r] = W_up ? W_up + le * exp_bytes_up + ff * rb
                        : W_gate + le * exp_bytes_gate + (static_cast<size_t>(FF) + ff) * rb;
        }
        const float* x = X + m * static_cast<size_t>(K);
        float ag[R], au[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            ag[r] = 0.0f;
            au[r] = 0.0f;
        }
        #pragma unroll UN
        for (int b = 0; b < K / 256; ++b) {
            const size_t off = static_cast<size_t>(b) * block_bytes(WType);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                accumulate_moe_block_g<WType>(g[r] + off, lut, gridt, x, b * 256, lane, ag[r]);
                accumulate_moe_block_g<WType>(u[r] + off, lut, gridt, x, b * 256, lane, au[r]);
            }
        }
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            const float gv = sycl::reduce_over_group(sg, ag[r], sycl::plus<float>());
            const float uv = sycl::reduce_over_group(sg, au[r], sycl::plus<float>());
            if (lane == 0 && ff0 + r < FF) out[out_base + r] = GateUpKernel<WType, USE_GEGLU>::act_mul(gv, uv);
        }
    }
};

template <uint32_t WType, int R>
struct DownIqKernel {
    static_assert(kIqMoeFastDown<WType> && (R == 1 || R == 2));
    const uint8_t* W;
    const float* act;
    const int32_t* exp_ids;
    const float* exp_wts;
    float* out;
    const DeviceLut* lut;
    size_t rb, exp_bytes;
    size_t jobs;
    int jobs_per_m, top_k, E, FF, exp_lo, exp_hi;
    bool add_to_out;

    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>
        };
    }

    void operator()(sycl::nd_item<1> it) const {
        const auto* gridt = iq_grid_slm<WType>(it, lut);
        const auto sg = it.get_sub_group();
        const size_t job = static_cast<size_t>(it.get_group(0)) * WG_SG + sg.get_group_linear_id();
        if (job >= jobs) return;
        const int row0 = static_cast<int>(job % static_cast<size_t>(jobs_per_m)) * R;
        const int m = static_cast<int>(job / static_cast<size_t>(jobs_per_m));
        const int lane = static_cast<int>(sg.get_local_linear_id());
        float sum[R];
        #pragma unroll
        for (int r = 0; r < R; ++r) sum[r] = 0.0f;
        for (int ki = 0; ki < top_k; ++ki) {
            const size_t mk = static_cast<size_t>(m) * static_cast<size_t>(top_k) + static_cast<size_t>(ki);
            const int eid = exp_ids[mk];
            // Expert range is checked before exp_wts, activations, or weight loads.
            if (eid < exp_lo || eid >= exp_hi) continue;
            const float wt = exp_wts[mk];
            const float* x = act + mk * static_cast<size_t>(FF);
            const uint8_t* we = W + static_cast<size_t>(eid - exp_lo) * exp_bytes;
            float a[R];
            #pragma unroll
            for (int r = 0; r < R; ++r) a[r] = 0.0f;
            for (int b = 0; b < FF / 256; ++b) {
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    const uint8_t* w = we + static_cast<size_t>(sycl::min(row0 + r, E - 1)) * rb +
                                       static_cast<size_t>(b) * block_bytes(WType);
                    accumulate_moe_block_g<WType>(w, lut, gridt, x, b * 256, lane, a[r]);
                }
            }
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                const float dot = sycl::reduce_over_group(sg, a[r], sycl::plus<float>());
                if (lane == 0) sum[r] = mac(sum[r], wt, dot);
            }
        }
        if (lane == 0) {
            float* dst = out + static_cast<size_t>(m) * E;
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                if (row0 + r < E) {
                    if (add_to_out) dst[row0 + r] += sum[r];
                    else dst[row0 + r] = sum[r];
                }
            }
        }
    }
};

inline bool iq3s_moe_fast() {
    static const bool on = [] {
        const char* e = std::getenv("B70_IQ3S_MOE_FAST");
        return !(e && e[0] == '0');
    }();
    return on;
}

inline bool iq_moe_unroll() {
    static const bool on = [] {
        const char* e = std::getenv("B70_IQ_MOE_UNROLL");
        return !(e && e[0] == '0');
    }();
    return on;
}

inline bool iq3s_down_odd8() {
    static const bool on = [] {
        const char* e = std::getenv("B70_IQ3S_DOWN_ODD8");
        return !(e && e[0] == '0');
    }();
    return on;
}

// Opt-in only (B70_IQ3S_SKIP_NONLOCAL_SLM=1, default false): Wave-18A Hardware Promotion Gate showed
// -0.20%/-0.23% on 4x M=1 (local-WG critical path waits on pre-barrier exp_ids load while nonlocal WGs retire early).
inline bool iq3s_skip_nonlocal_slm_default() {
    static const bool on = [] {
        const char* e = std::getenv("B70_IQ3S_SKIP_NONLOCAL_SLM");
        return e && (std::strcmp(e, "1") == 0 || std::strcmp(e, "true") == 0 ||
                     std::strcmp(e, "on") == 0 || std::strcmp(e, "yes") == 0);
    }();
    return on;
}

inline bool iq_moe_fast() {
    static const bool on = [] {
        const char* e = std::getenv("B70_IQ_MOE_FAST");
        return !(e && e[0] == '0');
    }();
    return on;
}

// Default fast-path switch per type: B70_IQ3S_MOE_FAST for IQ3_S, B70_IQ_MOE_FAST for kIqMoeFast types.
template <uint32_t T>
inline bool moe_fast_default() {
    if constexpr (T == GGML_IQ3_S) return iq3s_moe_fast();
    else if constexpr (kIqMoeFast<T>) return iq_moe_fast();
    else return false;
}

inline bool aligned4(const void* p) {
    return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u;
}

inline bool common_dims(uint32_t type, int M, int top_k, int ff, int k, int elo, int ehi) {
    return M > 0 && top_k > 0 && ff > 0 && k > 0 && (k % (type == GGML_Q2_0 ? 64 : 256)) == 0 &&
           elo >= 0 && ehi >= elo;
}

inline size_t ceil_div_sz(size_t a, size_t b) {
    return a == 0 ? 0 : (a - 1) / b + 1;
}

// Reader coverage only, owned by the caller (runtime/iq3s_gu_stats_sink.hpp for the engine).
// Counting aligned groups requires a synchronous router readback.
struct iq3s_gu_stats {
    std::atomic<uint64_t> raw_calls_m1{0}, raw_calls_m_gt1{0}, grouped_small_m_calls{0};
    std::atomic<uint64_t> groups_total{0}, groups_aligned{0};
    std::atomic<uint64_t> groups_aligned_local{0}, groups_aligned_nonlocal{0}, logical_slm_bytes_skipped{0};

    static bool enabled() {
        static const bool on = [] {
            const char* e = std::getenv("B70_IQ3S_GU_STATS");
            return e && std::strcmp(e, "1") == 0;
        }();
        return on;
    }

    void record_raw(sycl::queue& q, const int32_t* ids, int M, int top_k, int elo, int ehi,
                    size_t jobs, int jobs_per_mk, bool aligned, bool use_skip_slm, bool slm_reader) {
        (M == 1 ? raw_calls_m1 : raw_calls_m_gt1).fetch_add(1, std::memory_order_relaxed);
        const size_t groups = ceil_div_sz(jobs, WG_SG);
        groups_total.fetch_add(groups, std::memory_order_relaxed);
        if (!aligned || !slm_reader || !q.is_in_order()) return;
        std::vector<int32_t> experts(static_cast<size_t>(M) * top_k);
        q.memcpy(experts.data(), ids, experts.size() * sizeof(int32_t));
        q.wait_and_throw();
        uint64_t local = 0;
        for (int32_t eid : experts)
            if (eid >= elo && eid < ehi) local += jobs_per_mk / WG_SG;
        const uint64_t nonlocal = groups - local;
        groups_aligned.fetch_add(groups, std::memory_order_relaxed);
        groups_aligned_local.fetch_add(local, std::memory_order_relaxed);
        groups_aligned_nonlocal.fetch_add(nonlocal, std::memory_order_relaxed);
        if (use_skip_slm) logical_slm_bytes_skipped.fetch_add(nonlocal * 2048ULL, std::memory_order_relaxed);
    }

    ~iq3s_gu_stats() {
        if (!enabled() || !(raw_calls_m1.load() || raw_calls_m_gt1.load() || grouped_small_m_calls.load())) return;
        std::fprintf(stderr, "[iq3s-gu-stats] raw_m1=%" PRIu64 " raw_mgt1=%" PRIu64 " grouped_sm=%" PRIu64
                     " groups_total=%" PRIu64 " aligned=%" PRIu64 " local=%" PRIu64 " nonlocal=%" PRIu64
                     " logical_slm_bytes_skipped=%" PRIu64 "\n",
                     raw_calls_m1.load(), raw_calls_m_gt1.load(), grouped_small_m_calls.load(), groups_total.load(),
                     groups_aligned.load(), groups_aligned_local.load(), groups_aligned_nonlocal.load(),
                     logical_slm_bytes_skipped.load());
    }
};

// The router and matrix shapes are supplied independently at the dispatch boundary.
// Check byte extents before multiplying them into device pointer offsets.
inline bool routed_extents_fit(int M, int top_k, int FF, size_t expert_rows,
                               size_t rb, int elo, int ehi) {
    constexpr size_t limit = std::numeric_limits<size_t>::max();
    const size_t routes = static_cast<size_t>(M) * top_k;
    const size_t experts = static_cast<size_t>(ehi - elo);
    return routes <= (limit / sizeof(float)) / static_cast<size_t>(FF) &&
           (!experts || expert_rows <= (limit / experts) / rb);
}

template <typename Kernel>
inline void launch_nd(sycl::queue& q, size_t jobs, Kernel kernel) {
    const size_t groups = ceil_div_sz(jobs, static_cast<size_t>(WG_SG));
    if (groups > std::numeric_limits<size_t>::max() / (WG_SG * SG))
        throw std::overflow_error("I-quant work-item count overflow");
    prof_emit(q.parallel_for(sycl::nd_range<1>(groups * static_cast<size_t>(WG_SG * SG), WG_SG * SG), kernel));
}

inline void q20_gemm(sycl::queue& q, const uint8_t* W, const float* X, float* Y,
                     int N, int K, int M, const float* bias, bool add) {
    const size_t tiles = ceil_div_sz(static_cast<size_t>(M), static_cast<size_t>(DENSE_MTILE));
    const size_t jobs = static_cast<size_t>(N) * tiles;
    launch_nd(q, jobs, Q20GemmKernel{{}, W, X, Y, bias, row_bytes(GGML_Q2_0, K), jobs, N, K, M, add});
}

inline void q20_gate(sycl::queue& q, bool geglu, const uint8_t* Wg, const uint8_t* Wu,
                     const float* X, const int32_t* ids, float* out, int M, int top_k,
                     int FF, int K, int elo, int ehi) {
    const size_t rb = row_bytes(GGML_Q2_0, K);
    const size_t ebg = rb * static_cast<size_t>(FF) * (Wu ? 1u : 2u);
    const size_t ebu = rb * static_cast<size_t>(FF);
    const size_t jobs = static_cast<size_t>(M) * top_k * FF;
    if (geglu) launch_nd(q, jobs, Q20GateUpKernel<true>{{}, Wg, Wu, X, ids, out, rb, ebg, ebu, jobs,
                                                        FF, top_k, FF, K, elo, ehi});
    else launch_nd(q, jobs, Q20GateUpKernel<false>{{}, Wg, Wu, X, ids, out, rb, ebg, ebu, jobs,
                                                   FF, top_k, FF, K, elo, ehi});
}

inline void q20_down(sycl::queue& q, const uint8_t* W, const float* act,
                     const int32_t* ids, const float* wts, float* out, int M,
                     int top_k, int E, int FF, bool add, int elo, int ehi) {
    const size_t rb = row_bytes(GGML_Q2_0, FF);
    const size_t jobs = static_cast<size_t>(M) * E;
    launch_nd(q, jobs, Q20DownKernel{{}, W, act, ids, wts, out, rb, rb * static_cast<size_t>(E), jobs,
                                     top_k, E, FF, elo, ehi, add});
}

template <uint32_t T>
inline void gemm_typed(sycl::queue& q, const uint8_t* W, const float* X, float* Y,
                       int N, int K, int M, const float* bias, bool add,
                       const DeviceLut* lut) {
    const size_t tiles = ceil_div_sz(static_cast<size_t>(M), static_cast<size_t>(DENSE_MTILE));
    const size_t jobs = static_cast<size_t>(N) * tiles;
    launch_nd(q, jobs, GemmKernel<T>{W, X, Y, bias, lut, row_bytes(T, K), jobs,
                                    N, K, M, add});
}

template <uint32_t T>
inline void gate_typed(sycl::queue& q, bool geglu, const uint8_t* Wg, const uint8_t* Wu,
                       const float* X, const int32_t* ids, float* out, int M, int top_k,
                       int FF, int K, int elo, int ehi, const DeviceLut* lut,
                       bool fast = moe_fast_default<T>(), bool skip_nonlocal_slm = iq3s_skip_nonlocal_slm_default(),
                       iq3s_gu_stats* out_stats = nullptr) {
    (void)out_stats;
    const size_t rb = row_bytes(T, K);
    const size_t ebg = rb * (Wu ? static_cast<size_t>(FF) : static_cast<size_t>(FF) * 2u);
    const size_t ebu = rb * static_cast<size_t>(FF);
    if constexpr (kIqMoeFast<T>) {
        if (fast) {
            constexpr int RF = GateUpIqKernel<T, false>::R;
            const int jpm = static_cast<int>(ceil_div_sz(static_cast<size_t>(FF), static_cast<size_t>(RF)));
            const size_t jf = static_cast<size_t>(M) * static_cast<size_t>(top_k) * static_cast<size_t>(jpm);
            auto run_iq = [&](auto geglu_c, auto un_c) {
                launch_nd(q, jf, GateUpIqKernel<T, decltype(geglu_c)::value, decltype(un_c)::value>{
                                     Wg, Wu, X, ids, out, lut, rb, ebg, ebu, jf, jpm, top_k, FF, K, elo, ehi});
            };
            using UnOn = std::integral_constant<int, kIqMoeGuUnroll<T>>;
            using UnOff = std::integral_constant<int, 1>;
            const bool un = kIqMoeGuUnroll<T> > 1 && iq_moe_unroll();
            if (geglu) { if (un) run_iq(std::true_type{}, UnOn{}); else run_iq(std::true_type{}, UnOff{}); }
            else { if (un) run_iq(std::false_type{}, UnOn{}); else run_iq(std::false_type{}, UnOff{}); }
            return;
        }
    }
    constexpr int R = GateUpKernel<T, false>::R;
    const int jobs_per_mk = static_cast<int>(ceil_div_sz(static_cast<size_t>(FF), static_cast<size_t>(R)));
    const size_t jobs = static_cast<size_t>(M) * static_cast<size_t>(top_k) * static_cast<size_t>(jobs_per_mk);
    bool use_skip_slm = false;
    if constexpr (T == GGML_IQ3_S) {
        const bool aligned = jobs_per_mk > 0 && (jobs_per_mk % WG_SG) == 0 &&
                             (jobs % static_cast<size_t>(WG_SG)) == 0 &&
                             jobs <= static_cast<size_t>(std::numeric_limits<uint32_t>::max());
        use_skip_slm = fast && skip_nonlocal_slm && aligned;
        if (out_stats)
            out_stats->record_raw(q, ids, M, top_k, elo, ehi, jobs, jobs_per_mk, aligned, use_skip_slm, fast);
    }
    auto run = [&](auto geglu_c, auto fast_c, auto skip_c) {
        launch_nd(q, jobs, GateUpKernel<T, decltype(geglu_c)::value, decltype(fast_c)::value, decltype(skip_c)::value>{
                               Wg, Wu, X, ids, out, lut, rb, ebg, ebu, jobs, jobs_per_mk, top_k, FF, K, elo, ehi});
    };
    using F = std::false_type;
    using Tr = std::true_type;
    if constexpr (T == GGML_IQ3_S) {
        if (fast) {
            if (use_skip_slm) {
                if (geglu) run(Tr{}, Tr{}, Tr{});
                else run(F{}, Tr{}, Tr{});
            } else {
                if (geglu) run(Tr{}, Tr{}, F{});
                else run(F{}, Tr{}, F{});
            }
            return;
        }
    }
    if (geglu) run(Tr{}, F{}, F{});
    else run(F{}, F{}, F{});
}

template <uint32_t T>
inline void down_typed(sycl::queue& q, const uint8_t* W, const float* act,
                       const int32_t* ids, const float* wts, float* out, int M,
                       int top_k, int E, int FF, bool add, int elo, int ehi,
                       const DeviceLut* lut, bool fast = moe_fast_default<T>()) {
    const size_t rb = row_bytes(T, FF);
    if constexpr (kIqMoeFastDown<T>) {
        if (fast) {
            auto launch = [&](auto r_c) {
                constexpr int RF = decltype(r_c)::value;
                const int jpm = static_cast<int>(ceil_div_sz(static_cast<size_t>(E), static_cast<size_t>(RF)));
                const size_t jf = static_cast<size_t>(M) * static_cast<size_t>(jpm);
                launch_nd(q, jf, DownIqKernel<T, RF>{W, act, ids, wts, out, lut, rb, rb * static_cast<size_t>(E), jf,
                                                     jpm, top_k, E, FF, elo, ehi, add});
            };
            if (M == 1 || M % 2 == 0) launch(std::integral_constant<int, 2>{});
            else launch(std::integral_constant<int, 1>{});
            return;
        }
    }
    if constexpr (T == GGML_IQ3_S) {
        if (fast && top_k <= DownIq3sKernel::kMaxTopK) {
            auto launch = [&](auto kr_c) {
                using K = DownIq3sKernelT<decltype(kr_c)::value>;
                const int gpm = static_cast<int>(ceil_div_sz(static_cast<size_t>(E), static_cast<size_t>(K::kRows)));
                const size_t groups = static_cast<size_t>(M) * static_cast<size_t>(gpm);
                prof_emit(q.parallel_for(
                    sycl::nd_range<1>(groups * static_cast<size_t>(WG_SG * SG), WG_SG * SG),
                    K{W, act, ids, wts, out, lut, rb, rb * static_cast<size_t>(E), gpm, top_k, E, FF, elo, ehi, add}));
            };
            if (M >= 3 && (M & 1) && iq3s_down_odd8()) launch(std::integral_constant<int, 8>{});
            else launch(std::integral_constant<int, 16>{});
            return;
        }
    }
    constexpr int R = DownKernel<T, false>::R;
    const int jobs_per_m = static_cast<int>(ceil_div_sz(static_cast<size_t>(E), static_cast<size_t>(R)));
    const size_t jobs = static_cast<size_t>(M) * static_cast<size_t>(jobs_per_m);
    if constexpr (T == GGML_IQ3_S) {
        if (M == 1) {
            launch_nd(q, jobs, DownKernel<T, true>{W, act, ids, wts, out, lut, rb,
                                                   rb * static_cast<size_t>(E), jobs, jobs_per_m,
                                                   top_k, E, FF, elo, ehi, add});
        } else {
            launch_nd(q, jobs, DownKernel<T, false>{W, act, ids, wts, out, lut, rb,
                                                    rb * static_cast<size_t>(E), jobs, jobs_per_m,
                                                    top_k, E, FF, elo, ehi, add});
        }
    } else {
        launch_nd(q, jobs, DownKernel<T, false>{W, act, ids, wts, out, lut, rb,
                                                rb * static_cast<size_t>(E), jobs, jobs_per_m,
                                                top_k, E, FF, elo, ehi, add});
    }
}

} // namespace iquant_detail

inline bool try_launch_iquant_gemm(
    sycl::queue& q, uint32_t wtype, const uint8_t* W, const float* X, float* Y,
    int N, int K, int M, const float* bias = nullptr, bool add_to_y = false,
    const iquant_detail::DeviceLut* owned_lut = nullptr
) {
    using namespace iquant_detail;
    if (!supported(wtype) || !W || !X || !Y || N <= 0 || K <= 0 || M <= 0 ||
        K % (wtype == GGML_Q2_0 ? 64 : 256) || !aligned4(X) || !aligned4(Y) ||
        (bias && !aligned4(bias))) return false;
    if ((wtype == GGML_Q2_0 || wtype == GGML_IQ1_S) && !q.is_in_order()) return false;
    if (wtype == GGML_Q2_0) {
        q20_gemm(q, W, X, Y, N, K, M, bias, add_to_y);
        return true;
    }
    const DeviceLut* lut = owned_lut ? owned_lut : device_lut(q);
    if (!lut) return false;
    switch (wtype) {
        case GGML_IQ1_S:   gemm_typed<GGML_IQ1_S>(q,W,X,Y,N,K,M,bias,add_to_y,lut); break;
        case GGML_IQ1_M:   gemm_typed<GGML_IQ1_M>(q,W,X,Y,N,K,M,bias,add_to_y,lut); break;
        case GGML_IQ2_XXS: gemm_typed<GGML_IQ2_XXS>(q,W,X,Y,N,K,M,bias,add_to_y,lut); break;
        case GGML_IQ2_XS:  gemm_typed<GGML_IQ2_XS>(q,W,X,Y,N,K,M,bias,add_to_y,lut); break;
        case GGML_IQ2_S:   gemm_typed<GGML_IQ2_S>(q,W,X,Y,N,K,M,bias,add_to_y,lut); break;
        case GGML_IQ3_XXS: gemm_typed<GGML_IQ3_XXS>(q,W,X,Y,N,K,M,bias,add_to_y,lut); break;
        case GGML_IQ3_S:   gemm_typed<GGML_IQ3_S>(q,W,X,Y,N,K,M,bias,add_to_y,lut); break;
        case GGML_IQ4_XS:  gemm_typed<GGML_IQ4_XS>(q,W,X,Y,N,K,M,bias,add_to_y,lut); break;
        default: return false;
    }
    return true;
}

inline bool try_launch_iquant_moe_gate_up_act(
    sycl::queue& q, uint32_t wtype, bool use_geglu,
    const uint8_t* W_gate, const uint8_t* W_up, const float* X,
    const int32_t* exp_ids, float* act_out, int M, int top_k, int FF_exp, int K,
    int exp_lo = 0, int exp_hi = 1 << 30, bool skip_nonlocal_slm = iquant_detail::iq3s_skip_nonlocal_slm_default(),
    iquant_detail::iq3s_gu_stats* out_stats = nullptr   // IQ3_S only: counts this launch (forces a router readback)
) {
    using namespace iquant_detail;
    if (!supported(wtype) || !W_gate || !X || !exp_ids || !act_out ||
        !common_dims(wtype,M,top_k,FF_exp,K,exp_lo,exp_hi) || !aligned4(X) ||
        !aligned4(exp_ids) || !aligned4(act_out)) return false;
    if (wtype == GGML_Q2_0 || wtype == GGML_IQ1_S) {
        const size_t expert_rows = static_cast<size_t>(FF_exp) * (W_up ? 1u : 2u);
        if (!q.is_in_order() || !routed_extents_fit(M, top_k, FF_exp, expert_rows,
                                                    row_bytes(wtype, K), exp_lo, exp_hi)) return false;
    }
    if (wtype == GGML_Q2_0) {
        q20_gate(q, use_geglu, W_gate, W_up, X, exp_ids, act_out, M, top_k, FF_exp, K, exp_lo, exp_hi);
        return true;
    }
    const DeviceLut* lut = device_lut(q);
    if (!lut) return false;
    switch (wtype) {
        case GGML_IQ1_S: gate_typed<GGML_IQ1_S>(q,use_geglu,W_gate,W_up,X,exp_ids,act_out,M,top_k,FF_exp,K,exp_lo,exp_hi,lut); break;
        case GGML_IQ1_M: gate_typed<GGML_IQ1_M>(q,use_geglu,W_gate,W_up,X,exp_ids,act_out,M,top_k,FF_exp,K,exp_lo,exp_hi,lut); break;
        case GGML_IQ2_XXS: gate_typed<GGML_IQ2_XXS>(q,use_geglu,W_gate,W_up,X,exp_ids,act_out,M,top_k,FF_exp,K,exp_lo,exp_hi,lut); break;
        case GGML_IQ2_XS: gate_typed<GGML_IQ2_XS>(q,use_geglu,W_gate,W_up,X,exp_ids,act_out,M,top_k,FF_exp,K,exp_lo,exp_hi,lut); break;
        case GGML_IQ2_S: gate_typed<GGML_IQ2_S>(q,use_geglu,W_gate,W_up,X,exp_ids,act_out,M,top_k,FF_exp,K,exp_lo,exp_hi,lut); break;
        case GGML_IQ3_XXS: gate_typed<GGML_IQ3_XXS>(q,use_geglu,W_gate,W_up,X,exp_ids,act_out,M,top_k,FF_exp,K,exp_lo,exp_hi,lut); break;
        case GGML_IQ3_S: gate_typed<GGML_IQ3_S>(q,use_geglu,W_gate,W_up,X,exp_ids,act_out,M,top_k,FF_exp,K,exp_lo,exp_hi,lut,
                                                moe_fast_default<GGML_IQ3_S>(), skip_nonlocal_slm, out_stats); break;
        case GGML_IQ4_XS: gate_typed<GGML_IQ4_XS>(q,use_geglu,W_gate,W_up,X,exp_ids,act_out,M,top_k,FF_exp,K,exp_lo,exp_hi,lut); break;
        default: return false;
    }
    return true;
}

inline bool try_launch_iquant_moe_down_reduce(
    sycl::queue& q, uint32_t wtype, const uint8_t* W_down, const float* act_in,
    const int32_t* exp_ids, const float* exp_wts, float* out,
    int M, int top_k, int E, int FF_exp, bool add_to_out = false,
    int exp_lo = 0, int exp_hi = 1 << 30
) {
    using namespace iquant_detail;
    if (!supported(wtype) || !W_down || !act_in || !exp_ids || !exp_wts || !out ||
        E <= 0 || !common_dims(wtype,M,top_k,FF_exp,FF_exp,exp_lo,exp_hi) ||
        !aligned4(act_in) || !aligned4(exp_ids) || !aligned4(exp_wts) || !aligned4(out)) return false;
    if (wtype == GGML_Q2_0 || wtype == GGML_IQ1_S) {
        if (!q.is_in_order() || !routed_extents_fit(M, top_k, FF_exp, static_cast<size_t>(E),
                                                    row_bytes(wtype, FF_exp), exp_lo, exp_hi)) return false;
    }
    if (wtype == GGML_Q2_0) {
        q20_down(q, W_down, act_in, exp_ids, exp_wts, out, M, top_k, E, FF_exp, add_to_out, exp_lo, exp_hi);
        return true;
    }
    const DeviceLut* lut = device_lut(q);
    if (!lut) return false;
    switch (wtype) {
        case GGML_IQ1_S: down_typed<GGML_IQ1_S>(q,W_down,act_in,exp_ids,exp_wts,out,M,top_k,E,FF_exp,add_to_out,exp_lo,exp_hi,lut); break;
        case GGML_IQ1_M: down_typed<GGML_IQ1_M>(q,W_down,act_in,exp_ids,exp_wts,out,M,top_k,E,FF_exp,add_to_out,exp_lo,exp_hi,lut); break;
        case GGML_IQ2_XXS: down_typed<GGML_IQ2_XXS>(q,W_down,act_in,exp_ids,exp_wts,out,M,top_k,E,FF_exp,add_to_out,exp_lo,exp_hi,lut); break;
        case GGML_IQ2_XS: down_typed<GGML_IQ2_XS>(q,W_down,act_in,exp_ids,exp_wts,out,M,top_k,E,FF_exp,add_to_out,exp_lo,exp_hi,lut); break;
        case GGML_IQ2_S: down_typed<GGML_IQ2_S>(q,W_down,act_in,exp_ids,exp_wts,out,M,top_k,E,FF_exp,add_to_out,exp_lo,exp_hi,lut); break;
        case GGML_IQ3_XXS: down_typed<GGML_IQ3_XXS>(q,W_down,act_in,exp_ids,exp_wts,out,M,top_k,E,FF_exp,add_to_out,exp_lo,exp_hi,lut); break;
        case GGML_IQ3_S: down_typed<GGML_IQ3_S>(q,W_down,act_in,exp_ids,exp_wts,out,M,top_k,E,FF_exp,add_to_out,exp_lo,exp_hi,lut); break;
        case GGML_IQ4_XS: down_typed<GGML_IQ4_XS>(q,W_down,act_in,exp_ids,exp_wts,out,M,top_k,E,FF_exp,add_to_out,exp_lo,exp_hi,lut); break;
        default: return false;
    }
    return true;
}

} // namespace b70
