#pragma once
// Muse Glimmer 1.5 native vision encoder. Host helpers remain usable in
// B70_SHARED_HOST_ONLY; device code intentionally shares no ViT/GEMV header.
#include "muse_glimmer_vision_host.hpp"

#include <cstdio>
#include <cstdlib>
#ifndef B70_SHARED_HOST_ONLY
#include "device.hpp"
#include "dispatch_m.hpp"
#ifndef B70_XE_LPG
#include <sycl/ext/intel/esimd.hpp>
#include <sycl/ext/intel/esimd/xmx/dpas.hpp>
#include <sycl/ext/intel/experimental/esimd/memory.hpp>
#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#endif
#include <sycl/sycl.hpp>
#include <bit>
#include <chrono>
#endif

namespace b70::muse::vision {

class Sha256 {
public:
    Sha256() { reset(); }
    void reset() {
        static constexpr uint32_t init[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                                             0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
        std::copy(std::begin(init), std::end(init), h_);
        len_ = 0;
        fill_ = 0;
    }
    void update(const void* data, size_t n) {
        const auto* p = static_cast<const uint8_t*>(data);
        len_ += uint64_t(n);
        while (n) {
            const size_t take = std::min(n, size_t(64) - fill_);
            std::memcpy(buf_ + fill_, p, take);
            fill_ += take;
            p += take;
            n -= take;
            if (fill_ == 64) { block(buf_); fill_ = 0; }
        }
    }
    std::array<uint8_t, 32> digest() {
        const uint64_t bits = len_ * 8u;
        const uint8_t one = 0x80, zero = 0;
        update(&one, 1);
        while (fill_ != 56) update(&zero, 1);
        uint8_t tail[8];
        for (int i = 0; i < 8; ++i) tail[i] = uint8_t(bits >> (56 - 8 * i));
        update(tail, 8);
        std::array<uint8_t, 32> out{};
        for (int i = 0; i < 8; ++i)
            for (int j = 0; j < 4; ++j) out[size_t(4 * i + j)] = uint8_t(h_[i] >> (24 - 8 * j));
        return out;
    }
private:
    uint32_t h_[8];
    uint8_t buf_[64];
    uint64_t len_ = 0;
    size_t fill_ = 0;
    static uint32_t rotr(uint32_t x, int n) { return (x >> n) | (x << (32 - n)); }
    void block(const uint8_t* b) {
        static constexpr uint32_t k[64] = {
            0x428a2f98u,0x71374491u,0xb5c0fbcfu,0xe9b5dba5u,0x3956c25bu,0x59f111f1u,0x923f82a4u,0xab1c5ed5u,
            0xd807aa98u,0x12835b01u,0x243185beu,0x550c7dc3u,0x72be5d74u,0x80deb1feu,0x9bdc06a7u,0xc19bf174u,
            0xe49b69c1u,0xefbe4786u,0x0fc19dc6u,0x240ca1ccu,0x2de92c6fu,0x4a7484aau,0x5cb0a9dcu,0x76f988dau,
            0x983e5152u,0xa831c66du,0xb00327c8u,0xbf597fc7u,0xc6e00bf3u,0xd5a79147u,0x06ca6351u,0x14292967u,
            0x27b70a85u,0x2e1b2138u,0x4d2c6dfcu,0x53380d13u,0x650a7354u,0x766a0abbu,0x81c2c92eu,0x92722c85u,
            0xa2bfe8a1u,0xa81a664bu,0xc24b8b70u,0xc76c51a3u,0xd192e819u,0xd6990624u,0xf40e3585u,0x106aa070u,
            0x19a4c116u,0x1e376c08u,0x2748774cu,0x34b0bcb5u,0x391c0cb3u,0x4ed8aa4au,0x5b9cca4fu,0x682e6ff3u,
            0x748f82eeu,0x78a5636fu,0x84c87814u,0x8cc70208u,0x90befffau,0xa4506cebu,0xbef9a3f7u,0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = uint32_t(b[4*i]) << 24 | uint32_t(b[4*i+1]) << 16 | uint32_t(b[4*i+2]) << 8 | b[4*i+3];
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i-15],7) ^ rotr(w[i-15],18) ^ (w[i-15] >> 3);
            const uint32_t s1 = rotr(w[i-2],17) ^ rotr(w[i-2],19) ^ (w[i-2] >> 10);
            w[i] = w[i-16] + s0 + w[i-7] + s1;
        }
        uint32_t a=h_[0],bb=h_[1],c=h_[2],d=h_[3],e=h_[4],f=h_[5],g=h_[6],h=h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = h + (rotr(e,6)^rotr(e,11)^rotr(e,25)) + ((e&f)^(~e&g)) + k[i] + w[i];
            const uint32_t t2 = (rotr(a,2)^rotr(a,13)^rotr(a,22)) + ((a&bb)^(a&c)^(bb&c));
            h=g; g=f; f=e; e=d+t1; d=c; c=bb; bb=a; a=t1+t2;
        }
        h_[0]+=a; h_[1]+=bb; h_[2]+=c; h_[3]+=d; h_[4]+=e; h_[5]+=f; h_[6]+=g; h_[7]+=h;
    }
};

inline std::vector<uint8_t> read_rgb(const std::string& path, size_t bytes) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::invalid_argument("Muse vision: cannot open picture file " + path);
    std::vector<uint8_t> data(bytes);
    const size_t got = bytes ? std::fread(data.data(), 1, bytes, f) : 0;
    const int extra = std::fgetc(f);
    const bool close_ok = std::fclose(f) == 0;
    if (got != bytes || extra != EOF || !close_ok)
        throw std::invalid_argument("Muse vision: picture file must hold exactly width * height * 3 bytes");
    return data;
}

struct Geometry {
    int rw = 0, rh = 0, gw = 0, gh = 0, patches = 0, rows = 0;
    size_t rgb_bytes = 0;
};

inline int configured_max_tokens() {
    const char* s = std::getenv("B70_MUSE_VISION_MAX_TOKENS");
    if (!s || !*s) return 4096;
    char* end = nullptr;
    const long v = std::strtol(s, &end, 10);
    if (!end || *end || v < 1 || v > 4096)
        throw std::invalid_argument("B70_MUSE_VISION_MAX_TOKENS must be 1..4096");
    return int(v);
}

inline Geometry plan_geometry(int w, int h, int max_tokens = configured_max_tokens()) {
    const MuseVisionConfig cfg;
    const auto target = grid_size(w, h, cfg.patch_size, cfg.merge, max_tokens);
    Geometry g;
    g.rw = target.width; g.rh = target.height;
    g.gw = g.rw / cfg.patch_size; g.gh = g.rh / cfg.patch_size;
    g.patches = detail::area(g.gw, g.gh);
    g.rows = g.patches / (cfg.merge * cfg.merge);
    g.rgb_bytes = 3ull * detail::area(w, h);
    return g;
}

inline int32_t sanitize_lookup_token(int32_t id, bool picture) noexcept { return picture ? -1 : id; }
inline bool valid_lookup_proposal(const int32_t* ids, int n, int vocab) noexcept {
    for (int i = 0; i < n; ++i) if (ids[i] < 0 || ids[i] >= vocab) return false;
    return true;
}

inline constexpr size_t scratch_floats(int patches) {
    // x,xn,q,k,v,attn (6*1536), FFN/pixels (8960), output (4*6656/16).
    return size_t(patches) * (6 * 1536 + 8960 + 1664);
}
inline constexpr size_t metadata_ints(int max_patches) { return size_t(max_patches) * 8 + 3; }

inline size_t projector_weight_bytes(const MuseProjectorHeader& gg) {
    size_t bytes = 0;
    for (const auto& [name, t] : gg.tensors) {
        if (name == "v.patch_embd.weight.1" || name == "v.position_embd.weight") continue;
        bytes += t.nbytes;
    }
    return bytes;
}

inline size_t estimate_vram_bytes(const std::string& path) {
    MuseProjectorHeader gg(path);
    validate_mmproj(gg);
    const int max_patches = configured_max_tokens() * 4;
    const int initial_patches = std::min(max_patches, 4096);
    return projector_weight_bytes(gg) + scratch_floats(initial_patches) * sizeof(float) +
           metadata_ints(max_patches) * sizeof(int32_t);
}

#ifndef B70_SHARED_HOST_ONLY
namespace detail {
#ifndef B70_XE_LPG
namespace es = sycl::ext::intel::esimd;
namespace esx = sycl::ext::intel::experimental::esimd;
namespace xmx = sycl::ext::intel::esimd::xmx;
using bf = sycl::ext::oneapi::bfloat16;
using hf = sycl::half;
#endif

inline bool xmx_enabled() {
    const char* s = std::getenv("B70_VIT_XMX");
    return !s || (std::strcmp(s, "0") != 0 && std::strcmp(s, "false") != 0 && std::strcmp(s, "off") != 0);
}

struct Props {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<16>};
    }
};
#ifndef B70_XE_LPG
struct EsimdProps {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<1>};
    }
};
#endif

inline sycl::nd_range<1> flat(size_t count, size_t wg = 128) {
    return sycl::nd_range<1>((count + wg - 1) / wg * wg, wg);
}

inline float fp16_bits(uint16_t v) { return float(sycl::bit_cast<sycl::half>(v)); }
inline float bf16_bits(uint16_t v) { return sycl::bit_cast<float>(uint32_t(v) << 16); }

template<uint32_t Type>
inline float weight_at(const uint8_t* w, int row, int col, int cols) {
    if constexpr (Type == GGML_F32) {
        return reinterpret_cast<const float*>(w)[size_t(row) * cols + col];
    } else if constexpr (Type == GGML_BF16) {
        return bf16_bits(reinterpret_cast<const uint16_t*>(w)[size_t(row) * cols + col]);
    } else if constexpr (Type == GGML_Q8_0) {
        const size_t blocks = size_t(cols) / 32;
        const uint8_t* p = w + (size_t(row) * blocks + col / 32) * 34;
        uint16_t dbits = *reinterpret_cast<const uint16_t*>(p);
        return fp16_bits(dbits) * float(reinterpret_cast<const int8_t*>(p + 2)[col % 32]);
    } else if constexpr (Type == GGML_Q4_1) {
        const size_t blocks = size_t(cols) / 32;
        const uint8_t* p = w + (size_t(row) * blocks + col / 32) * 20;
        const uint16_t dbits = *reinterpret_cast<const uint16_t*>(p);
        const uint16_t mbits = *reinterpret_cast<const uint16_t*>(p + 2);
        const int j = col % 32;
        const uint8_t packed = p[4 + (j & 15)];
        const int q = j < 16 ? packed & 15 : packed >> 4;
        return fp16_bits(dbits) * q + fp16_bits(mbits);
    } else {
        static_assert(Type == GGML_F32, "unsupported Muse ViT weight");
    }
}

struct GeluErfKernel : Props {
    float* y;
    size_t count;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= count) return;
        const float v = y[i];
        y[i] = 0.5f * v * (1.f + sycl::erf(v * 0.7071067811865475f));
    }
};

#ifndef B70_XE_LPG
template<uint32_t Type, bool Fast>
struct GemmXmx : EsimdProps {
    static constexpr bool f32 = Type == GGML_F32;
    static constexpr bool one_pass = Fast && !f32;
    static constexpr int m_tiles = f32 ? 1 : 2;
    const uint8_t* w;
    const float* x;
    float* y;
    const float* bias;
    int rows, cols, n;
    bool add_to_y, gelu;

    ESIMD_INLINE void load_x_tile(int k0, int m_base, unsigned xp,
                                  es::simd<bf, 128>& ah,
                                  [[maybe_unused]] es::simd<bf, 128>& al) const SYCL_ESIMD_FUNCTION {
        auto av = esx::lsc_load_2d<float, 16, 8>(x, xp, n - 1, xp, k0, m_base);
        ah = es::convert<bf>(av);
        if constexpr (!one_pass) al = es::convert<bf>(av - es::convert<float>(ah));
    }

    ESIMD_INLINE void dpas_x(es::simd<float, 128>& acc, const es::simd<bf, 256>& bh,
                             const es::simd<bf, 128>& ah,
                             [[maybe_unused]] const es::simd<bf, 128>& al) const SYCL_ESIMD_FUNCTION {
        acc = xmx::dpas<8, 8, float>(acc, bh, ah);
        if constexpr (!one_pass) acc = xmx::dpas<8, 8, float>(acc, bh, al);
    }

    ESIMD_INLINE void dpas_wx(es::simd<float, 128>& acc, const es::simd<bf, 256>& bh,
                              [[maybe_unused]] const es::simd<bf, 256>& bl,
                              const es::simd<bf, 128>& ah,
                              [[maybe_unused]] const es::simd<bf, 128>& al) const SYCL_ESIMD_FUNCTION {
        acc = xmx::dpas<8, 8, float>(acc, bh, ah);
        if constexpr (!one_pass) {
            acc = xmx::dpas<8, 8, float>(acc, bh, al);
            acc = xmx::dpas<8, 8, float>(acc, bl, ah);
            acc = xmx::dpas<8, 8, float>(acc, bl, al);
        }
    }

    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        const int r0 = int(it.get_global_id(0)) * 16;
        const int m0 = int(it.get_global_id(1)) * (8 * m_tiles);
        if (r0 >= rows || m0 >= n) return;
        es::simd<float, 128> acc[m_tiles];
#pragma unroll
        for (int mt = 0; mt < m_tiles; ++mt) acc[mt] = 0.f;
        const unsigned xp = unsigned(cols * sizeof(float)) - 1;

        if constexpr (Type == GGML_BF16) {
            const unsigned wp = unsigned(cols * sizeof(uint16_t)) - 1;
            for (int k0 = 0; k0 < cols; k0 += 16) {
                auto pairs = esx::lsc_load_2d<uint32_t, 8, 16, 1, true>(
                    reinterpret_cast<const uint32_t*>(w), wp, rows - 1, wp, k0 / 2, r0);
                es::simd<bf, 256> bh = pairs.template bit_cast_view<bf>();
#pragma unroll
                for (int mt = 0; mt < m_tiles; ++mt) {
                    es::simd<bf, 128> ah;
                    [[maybe_unused]] es::simd<bf, 128> al;
                    load_x_tile(k0, m0 + mt * 8, xp, ah, al);
                    dpas_x(acc[mt], bh, ah, al);
                }
            }
        } else if constexpr (Type == GGML_Q4_1) {
            const size_t nblk = size_t(cols) / 32;
            const uint32_t stride = uint32_t(nblk * 20);
            const es::simd<uint32_t, 16> row_off(0u, stride);
            for (int k0 = 0; k0 < cols; k0 += 32) {
                const uint8_t* w_blk = w + (size_t(r0) * nblk + size_t(k0 / 32)) * 20;
                const auto hdr = es::gather<uint32_t, 16>(reinterpret_cast<const uint32_t*>(w_blk), row_off);
                es::simd<uint16_t, 16> d_u16 = es::convert<uint16_t>(hdr & 0xFFFFu);
                es::simd<uint16_t, 16> m_u16 = es::convert<uint16_t>(hdr >> 16);
                const es::simd<float, 16> d_f = es::convert<float>(d_u16.template bit_cast_view<hf>().read());
                const es::simd<float, 16> m_f = es::convert<float>(m_u16.template bit_cast_view<hf>().read());
                es::simd<uint32_t, 16> qw[4];
#pragma unroll
                for (int w_idx = 0; w_idx < 4; ++w_idx) {
                    qw[w_idx] = es::gather<uint32_t, 16>(
                        reinterpret_cast<const uint32_t*>(w_blk), row_off + uint32_t(4 + 4 * w_idx));
                }
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint32_t sbase = uint32_t(half * 4);
                    es::simd<bf, 256> bh;
                    [[maybe_unused]] es::simd<bf, 256> bl;
#pragma unroll
                    for (int w_idx = 0; w_idx < 4; ++w_idx) {
                        const int p0 = 2 * w_idx, p1 = 2 * w_idx + 1;
                        const es::simd<float, 16> vf0 = es::convert<float>((qw[w_idx] >> (sbase + 0)) & 0xFu) * d_f + m_f;
                        const es::simd<float, 16> vf1 = es::convert<float>((qw[w_idx] >> (sbase + 8)) & 0xFu) * d_f + m_f;
                        const es::simd<float, 16> vf2 = es::convert<float>((qw[w_idx] >> (sbase + 16)) & 0xFu) * d_f + m_f;
                        const es::simd<float, 16> vf3 = es::convert<float>((qw[w_idx] >> (sbase + 24)) & 0xFu) * d_f + m_f;
                        const es::simd<bf, 16> hi0 = es::convert<bf>(vf0);
                        const es::simd<bf, 16> hi1 = es::convert<bf>(vf1);
                        const es::simd<bf, 16> hi2 = es::convert<bf>(vf2);
                        const es::simd<bf, 16> hi3 = es::convert<bf>(vf3);
                        bh.template select<16, 2>(p0 * 32 + 0) = hi0;
                        bh.template select<16, 2>(p0 * 32 + 1) = hi1;
                        bh.template select<16, 2>(p1 * 32 + 0) = hi2;
                        bh.template select<16, 2>(p1 * 32 + 1) = hi3;
                        if constexpr (!one_pass) {
                            bl.template select<16, 2>(p0 * 32 + 0) = es::convert<bf>(vf0 - es::convert<float>(hi0));
                            bl.template select<16, 2>(p0 * 32 + 1) = es::convert<bf>(vf1 - es::convert<float>(hi1));
                            bl.template select<16, 2>(p1 * 32 + 0) = es::convert<bf>(vf2 - es::convert<float>(hi2));
                            bl.template select<16, 2>(p1 * 32 + 1) = es::convert<bf>(vf3 - es::convert<float>(hi3));
                        }
                    }
#pragma unroll
                    for (int mt = 0; mt < m_tiles; ++mt) {
                        es::simd<bf, 128> ah;
                        [[maybe_unused]] es::simd<bf, 128> al;
                        load_x_tile(k0 + half * 16, m0 + mt * 8, xp, ah, al);
                        dpas_wx(acc[mt], bh, bl, ah, al);
                    }
                }
            }
        } else if constexpr (Type == GGML_Q8_0) {
            const size_t nblk = size_t(cols) / 32;
            const uint32_t stride = uint32_t(nblk * 34);
            const es::simd<uint32_t, 16> row_off(0u, stride);
            for (int k0 = 0; k0 < cols; k0 += 32) {
                const uint8_t* w_blk = w + (size_t(r0) * nblk + size_t(k0 / 32)) * 34;
                auto d_u16 = es::gather<uint16_t, 16>(reinterpret_cast<const uint16_t*>(w_blk), row_off);
                const es::simd<float, 16> d_f = es::convert<float>(d_u16.template bit_cast_view<hf>().read());
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    es::simd<bf, 256> bh;
                    [[maybe_unused]] es::simd<bf, 256> bl;
#pragma unroll
                    for (int p = 0; p < 8; ++p) {
                        const auto pair_u16 = es::gather<uint16_t, 16>(
                            reinterpret_cast<const uint16_t*>(w_blk), row_off + uint32_t(2 + half * 16 + 2 * p));
                        const es::simd<int32_t, 16> u = es::convert<int32_t>(pair_u16);
                        const es::simd<float, 16> vf0 = es::convert<float>((u << 24) >> 24) * d_f;
                        const es::simd<float, 16> vf1 = es::convert<float>((u << 16) >> 24) * d_f;
                        const es::simd<bf, 16> hi0 = es::convert<bf>(vf0);
                        const es::simd<bf, 16> hi1 = es::convert<bf>(vf1);
                        bh.template select<16, 2>(p * 32 + 0) = hi0;
                        bh.template select<16, 2>(p * 32 + 1) = hi1;
                        if constexpr (!one_pass) {
                            bl.template select<16, 2>(p * 32 + 0) = es::convert<bf>(vf0 - es::convert<float>(hi0));
                            bl.template select<16, 2>(p * 32 + 1) = es::convert<bf>(vf1 - es::convert<float>(hi1));
                        }
                    }
#pragma unroll
                    for (int mt = 0; mt < m_tiles; ++mt) {
                        es::simd<bf, 128> ah;
                        [[maybe_unused]] es::simd<bf, 128> al;
                        load_x_tile(k0 + half * 16, m0 + mt * 8, xp, ah, al);
                        dpas_wx(acc[mt], bh, bl, ah, al);
                    }
                }
            }
        } else {
            for (int k0 = 0; k0 < cols; k0 += 16) {
                es::simd<bf, 128> ah, al;
                load_x_tile(k0, m0, xp, ah, al);
                es::simd<bf, 256> bh = bf(0.f), bl = bf(0.f);
#pragma unroll
                for (int k = 0; k < 16; ++k) {
#pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        const int at = (k / 2) * 32 + c * 2 + k % 2;
                        if (k0 + k < cols) {
                            const float v = weight_at<Type>(w, r0 + c, k0 + k, cols);
                            const bf hi = bf(v);
                            bh[at] = hi;
                            const float hif = sycl::bit_cast<float>(uint32_t(sycl::bit_cast<uint16_t>(hi)) << 16);
                            bl[at] = bf(v - hif);
                        }
                    }
                }
                acc[0] = xmx::dpas<8, 8, float>(acc[0], bh, ah);
                acc[0] = xmx::dpas<8, 8, float>(acc[0], bh, al);
                acc[0] = xmx::dpas<8, 8, float>(acc[0], bl, ah);
                acc[0] = xmx::dpas<8, 8, float>(acc[0], bl, al);
            }
        }

        es::simd<float, 16> bv = 0.f;
        if (bias) bv = es::block_load<float, 16>(bias + r0);
#pragma unroll
        for (int mt = 0; mt < m_tiles; ++mt) {
#pragma unroll
            for (int m = 0; m < 8; ++m) {
                const int row_idx = m0 + mt * 8 + m;
                if (row_idx >= n) break;
                float* dst = y + size_t(row_idx) * rows + r0;
                auto v = acc[mt].template select<16, 1>(m * 16).read() + bv;
                if (add_to_y) v += es::block_load<float, 16>(dst);
                es::block_store(dst, v);
            }
        }
    }
};
#endif

template<uint32_t Type>
struct GemmSimt : Props {
    const uint8_t* w;
    const float* x;
    float* y;
    const float* bias;
    int rows, cols, n;
    bool add_to_y, gelu;
    void operator()(sycl::nd_item<1> it) const {
        const size_t id = it.get_global_linear_id();
        if (id >= size_t(rows) * n) return;
        const int r = int(id % size_t(rows)), m = int(id / size_t(rows));
        float acc = 0.f;
        for (int k = 0; k < cols; ++k) acc += weight_at<Type>(w, r, k, cols) * x[size_t(m) * cols + k];
        if (bias) acc += bias[r];
        if (gelu) acc = 0.5f * acc * (1.f + sycl::erf(acc * 0.7071067811865475f));
        float* dst = y + id;
        *dst = add_to_y ? *dst + acc : acc;
    }
};

template<uint32_t Type>
inline void gemm_t(sycl::queue& q, const uint8_t* w, const float* x, float* y, const float* bias,
                   int rows, int cols, int n, bool add, bool gelu) {
#ifndef B70_XE_LPG
    if (xmx_enabled()) {
        constexpr bool is_f32 = (Type == GGML_F32);
        constexpr size_t m_tiles = is_f32 ? 1 : 2;
        constexpr size_t wg_m = is_f32 ? 1 : 2;
        const size_t group_m = 8 * m_tiles * wg_m;
        const sycl::nd_range<2> range({(size_t(rows) / 16 + 3) / 4 * 4,
                                       (size_t(n) + group_m - 1) / group_m * wg_m}, {4, wg_m});
        if (::b70::vit_fast_fp16_enabled() && !is_f32)
            q.parallel_for(range, GemmXmx<Type, true>{{}, w, x, y, bias, rows, cols, n, add, gelu});
        else
            q.parallel_for(range, GemmXmx<Type, false>{{}, w, x, y, bias, rows, cols, n, add, gelu});
        if (gelu) q.parallel_for(flat(size_t(rows)*n), GeluErfKernel{{},y,size_t(rows)*n});
        return;
    }
#endif
    q.parallel_for(flat(size_t(rows) * n), GemmSimt<Type>{{}, w, x, y, bias, rows, cols, n, add, gelu});
}

inline void gemm(sycl::queue& q, uint32_t type, const uint8_t* w, const float* x, float* y,
                 const float* bias, int rows, int cols, int n, bool add = false, bool gelu = false) {
    if (rows <= 0 || cols <= 0 || n <= 0 || rows % 16 ||
        ((type == GGML_Q4_1 || type == GGML_Q8_0) && cols % 32) ||
        (add && gelu))
        throw std::invalid_argument("Muse ViT GEMM dimensions");
    switch (type) {
        case GGML_Q4_1: return gemm_t<GGML_Q4_1>(q, w, x, y, bias, rows, cols, n, add, gelu);
        case GGML_Q8_0: return gemm_t<GGML_Q8_0>(q, w, x, y, bias, rows, cols, n, add, gelu);
        case GGML_BF16: return gemm_t<GGML_BF16>(q, w, x, y, bias, rows, cols, n, add, gelu);
        case GGML_F32: return gemm_t<GGML_F32>(q, w, x, y, bias, rows, cols, n, add, gelu);
        default: throw std::invalid_argument("Muse ViT GEMM weight type");
    }
}

struct LayerNormKernel : Props {
    const float *x, *w, *b;
    float* y;
    int rows, width;
    float eps;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int row = int(it.get_global_id(0) / 16), lane = int(sg.get_local_linear_id());
        if (row >= rows) return;
        const float* src = x + size_t(row) * width;
        float sum = 0.f;
        for (int i = lane; i < width; i += 16) sum += src[i];
        const float mean = sycl::reduce_over_group(sg, sum, sycl::plus<float>()) / width;
        float var = 0.f;
        for (int i = lane; i < width; i += 16) { const float d = src[i] - mean; var += d*d; }
        const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, var, sycl::plus<float>()) / width + eps);
        float* dst = y + size_t(row) * width;
        for (int i = lane; i < width; i += 16) dst[i] = (src[i] - mean) * inv * w[i] + b[i];
    }
};
inline void layer_norm(sycl::queue& q, const float* x, const float* w, const float* b, float* y,
                       int rows, int width = 1536, float eps = 1e-5f) {
    q.parallel_for(sycl::nd_range<1>(size_t(rows) * 16, 16), LayerNormKernel{{}, x,w,b,y,rows,width,eps});
}

struct PatchifyKernel : Props {
    const float* planar;
    float* out;
    int rw, gw, gh;
    void operator()(sycl::nd_item<1> it) const {
        const size_t id = it.get_global_linear_id(), count = size_t(gw) * gh * 588;
        if (id >= count) return;
        const int k = int(id % 588), token = int(id / 588);
        const int c = k / 196, p = k % 196, py = p / 14, px = p % 14;
        const int x = token % gw, y = token / gw;
        out[id] = planar[size_t(c) * rw * (gh * 14) + size_t(y * 14 + py) * rw + x * 14 + px];
    }
};
struct GatherKernel : Props {
    const float* x;
    float* y;
    const int32_t* perm;
    int n, width;
    void operator()(sycl::nd_item<1> it) const {
        const size_t id = it.get_global_linear_id();
        if (id >= size_t(n) * width) return;
        const int c = int(id % size_t(width)), t = int(id / size_t(width));
        y[id] = x[size_t(perm[t]) * width + c];
    }
};
struct PixelShuffleKernel : Props {
    const float* x;
    float* y;
    const int32_t* ds;
    int n;
    void operator()(sycl::nd_item<1> it) const {
        const size_t id = it.get_global_linear_id();
        if (id >= size_t(n) * 1536) return;
        const int s = int(id % 4), rest = int(id / 4), c = rest % 1536, o = rest / 1536;
        y[id] = x[size_t(ds[o * 4 + s]) * 1536 + c];
    }
};
struct Rope2dKernel : Props {
    float* x;
    const int32_t *pos_w, *pos_h;
    int n, heads, hd;
    float theta;
    void operator()(sycl::nd_item<1> it) const {
        const size_t id = it.get_global_linear_id(), pairs = size_t(hd) / 2;
        if (id >= size_t(n) * heads * pairs) return;
        const int p = int(id % pairs), z = int(id / pairs), head = z % heads, token = z / heads;
        const int half = hd / 2, pair = p % (half / 2), d = (p >= half / 2 ? half : 0) + pair * 2;
        const float freq = sycl::pow(theta, -2.f * pair / float(half));
        const float angle = float((p >= half / 2 ? pos_h : pos_w)[token]) * freq;
        const float cs = sycl::cos(angle), sn = sycl::sin(angle);
        float* v = x + (size_t(token) * heads + head) * hd + d;
        const float a = v[0], b = v[1];
        v[0] = a*cs - b*sn; v[1] = a*sn + b*cs;
    }
};
inline void rope2d(sycl::queue& q, float* x, const int32_t* pw, const int32_t* ph, int n) {
    q.parallel_for(flat(size_t(n) * 16 * 48), Rope2dKernel{{},x,pw,ph,n,16,96,10000.f});
}

struct SegmentAttentionSimt : Props {
    const float *q, *k, *v;
    float* out;
    const int32_t *offsets, *lens;
    int n, heads, hd, segments;
    float scale;
    void operator()(sycl::nd_item<1> it) const {
        const size_t id = it.get_global_linear_id();
        if (id >= size_t(n) * heads) return;
        const int head = int(id % heads), token = int(id / heads);
        int seg = 0;
        while (seg + 1 < segments && token >= offsets[seg] + lens[seg]) ++seg;
        const int begin = offsets[seg], end = begin + lens[seg];
        float acc[96];
#pragma unroll
        for (int d = 0; d < 96; ++d) acc[d] = 0.f;
        const float* qr = q + size_t(token) * heads * hd + head * hd;
        float mx = -std::numeric_limits<float>::infinity(), sum = 0.f;
        for (int j = begin; j < end; ++j) {
            const float* kr = k + size_t(j) * heads * hd + head * hd;
            float score = 0.f;
#pragma unroll
            for (int d = 0; d < 96; ++d) score += qr[d] * kr[d];
            score *= scale;
            const float next = sycl::fmax(mx, score), alpha = sycl::exp(mx-next), p = sycl::exp(score-next);
            const float* vr = v + size_t(j) * heads * hd + head * hd;
#pragma unroll
            for (int d = 0; d < 96; ++d) acc[d] = acc[d]*alpha + p*vr[d];
            sum = sum*alpha + p; mx = next;
        }
        float* dst = out + size_t(token) * heads * hd + head * hd;
        const float inv = 1.f / sum;
#pragma unroll
        for (int d = 0; d < 96; ++d) dst[d] = acc[d] * inv;
    }
};

#ifndef B70_XE_LPG
inline es::simd<hf,16> att_row(const float* p, int row, int head, int d, int n) SYCL_ESIMD_FUNCTION {
    es::simd<hf,16> out = hf(0.f);
    if (row < n) {
        auto f = es::block_load<float,16>(p + size_t(row)*1536 + head*96 + d);
        out = es::convert<hf>(es::min<float>(es::max<float>(f,-65504.f),65504.f));
    }
    return out;
}
inline es::simd<hf,16> att_row_lo(const float* p, int row, int head, int d, int n) SYCL_ESIMD_FUNCTION {
    es::simd<hf,16> out = hf(0.f);
    if (row < n) {
        auto f = es::block_load<float,16>(p + size_t(row)*1536 + head*96 + d);
        f = es::min<float>(es::max<float>(f,-65504.f),65504.f);
        const auto hi = es::convert<hf>(f);
        out = es::convert<hf>(f-es::convert<float>(hi));
    }
    return out;
}
template<bool Fast>
struct SegmentAttentionXmx : EsimdProps {
    static constexpr int tiles = 6, vtiles = 3, wg = 8, tile_bytes = 512;
    static constexpr unsigned k_bytes = 2*tiles*tile_bytes, v_bytes = 2*vtiles*tile_bytes;
    static constexpr unsigned klo = k_bytes;
    static constexpr unsigned vbase = Fast ? k_bytes : 2*k_bytes;
    static constexpr unsigned vlo = vbase + v_bytes;
    static constexpr unsigned qbase = Fast ? (vbase + v_bytes) : (vlo + v_bytes);
    static constexpr unsigned qlo = qbase + wg*tiles*128*sizeof(hf);
    static constexpr unsigned slm_bytes = Fast ? (qbase + wg*tiles*128*sizeof(hf)) : (qlo + wg*tiles*128*sizeof(hf));
    const float *q, *k, *v;
    float* out;
    const int32_t *offsets, *lens, *qbases;
    int segments, heads;
    float scale;
    void operator()(sycl::nd_item<2> it) const SYCL_ESIMD_KERNEL {
        es::slm_init<slm_bytes>();
        const int group = int(it.get_group(0)), lid = int(it.get_local_id(0)), head = int(it.get_group(1));
        int seg = 0;
        while (seg + 1 < segments && group >= qbases[seg+1]) ++seg;
        const int begin = offsets[seg], n = lens[seg];
        if (n <= 0) return;
        const int local_q = group - qbases[seg];
        if (local_q < 0) return;
        const int m0 = (local_q*wg + lid)*8;
        const float *qb = q + size_t(begin)*1536, *kb = k + size_t(begin)*1536, *vb = v + size_t(begin)*1536;
        const unsigned qoff = qbase + lid*tiles*128*sizeof(hf);
        [[maybe_unused]] const unsigned qoff_lo = qlo + lid*tiles*128*sizeof(hf);
#pragma unroll
        for (int dt = 0; dt < tiles; ++dt) {
            es::simd<hf,128> qt;
#pragma unroll
            for (int r = 0; r < 8; ++r)
                qt.template select<16,1>(r*16) = att_row(qb,m0+r,head,dt*16,n);
            es::slm_block_store<hf,128>(qoff + dt*128*sizeof(hf),qt);
            if constexpr (!Fast) {
                es::simd<hf,128> ql;
#pragma unroll
                for (int r = 0; r < 8; ++r)
                    ql.template select<16,1>(r*16) = att_row_lo(qb,m0+r,head,dt*16,n);
                es::slm_block_store<hf,128>(qoff_lo + dt*128*sizeof(hf),ql);
            }
        }
        const es::simd<uint32_t,8> pair_offset(0,16*sizeof(uint32_t));
        const es::simd<int,16> column(0,1);
#pragma unroll
        for (int oh = 0; oh < 2; ++oh) {
            es::simd<float,128> acc[vtiles];
            es::simd<float,8> maximum = -std::numeric_limits<float>::infinity(), sum = 0.f;
#pragma unroll
            for (int dt = 0; dt < vtiles; ++dt) acc[dt] = 0.f;
            for (int k0 = 0; k0 < n; k0 += 32) {
                for (int pair = lid; pair < 16; pair += wg) {
                    const int kr = k0 + pair*2;
#pragma unroll
                    for (int dt = 0; dt < tiles; ++dt) {
                        const unsigned off = ((pair/8)*tiles+dt)*tile_bytes;
#pragma unroll
                        for (int j = 0; j < 2; ++j) {
                            auto row = att_row(kb,kr+j,head,dt*16,n);
                            es::slm_scatter<uint32_t,8>(pair_offset + unsigned(off+(pair%8*2+j)*4),
                                                        row.template bit_cast_view<uint32_t>());
                            if constexpr (!Fast) {
                                auto lo = att_row_lo(kb,kr+j,head,dt*16,n);
                                es::slm_scatter<uint32_t,8>(pair_offset + unsigned(klo+off+(pair%8*2+j)*4),
                                                            lo.template bit_cast_view<uint32_t>());
                            }
                        }
                    }
#pragma unroll
                    for (int dt = 0; dt < vtiles; ++dt) {
                        const unsigned off = vbase + ((pair/8)*vtiles+dt)*tile_bytes;
                        es::simd<hf,32> vp;
                        vp.template select<16,2>(0) = att_row(vb,kr,head,(oh*vtiles+dt)*16,n);
                        vp.template select<16,2>(1) = att_row(vb,kr+1,head,(oh*vtiles+dt)*16,n);
                        es::slm_block_store<hf,32>(off + pair%8*32*sizeof(hf),vp);
                        if constexpr (!Fast) {
                            es::simd<hf,32> vl;
                            vl.template select<16,2>(0) = att_row_lo(vb,kr,head,(oh*vtiles+dt)*16,n);
                            vl.template select<16,2>(1) = att_row_lo(vb,kr+1,head,(oh*vtiles+dt)*16,n);
                            es::slm_block_store<hf,32>(vlo-vbase+off + pair%8*32*sizeof(hf),vl);
                        }
                    }
                }
                es::barrier();
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    if (k0 + half*16 >= n) break;
                    es::simd<float,128> scores = 0.f;
#pragma unroll
                    for (int dt = 0; dt < tiles; ++dt) {
                        auto b = es::slm_block_load<hf,256>((half*tiles+dt)*tile_bytes);
                        auto a = es::slm_block_load<hf,128>(qoff+dt*128*sizeof(hf));
                        scores = xmx::dpas<8,8,float>(scores,b,a);
                        if constexpr (!Fast) {
                            auto bl = es::slm_block_load<hf,256>(klo+(half*tiles+dt)*tile_bytes);
                            auto al = es::slm_block_load<hf,128>(qoff_lo+dt*128*sizeof(hf));
                            scores = xmx::dpas<8,8,float>(scores,bl,a);
                            scores = xmx::dpas<8,8,float>(scores,b,al);
                        }
                    }
                    es::simd<hf,128> prob;
                    [[maybe_unused]] es::simd<hf,128> prob_lo;
#pragma unroll
                    for (int r = 0; r < 8; ++r) {
                        auto s = scores.template select<16,1>(r*16).read()*scale;
                        const auto valid = column + k0 + half*16 < n;
                        s.merge(-std::numeric_limits<float>::infinity(),!valid);
                        const float old = maximum[r];
                        const float next = std::max(old,es::hmax<float>(s));
                        const float alpha = es::exp(old-next);
                        auto p = es::exp(s-next);
                        p.merge(0.f,!valid);
                        const auto p_hi = es::convert<hf>(p);
                        prob.template select<16,1>(r*16) = p_hi;
                        if constexpr (!Fast)
                            prob_lo.template select<16,1>(r*16) = es::convert<hf>(p - es::convert<float>(p_hi));
                        sum[r] = sum[r]*alpha + es::reduce<float>(p,std::plus<>{});
                        maximum[r] = next;
#pragma unroll
                        for (int dt = 0; dt < vtiles; ++dt)
                            acc[dt].template select<16,1>(r*16) *= alpha;
                    }
#pragma unroll
                    for (int dt = 0; dt < vtiles; ++dt) {
                        auto b = es::slm_block_load<hf,256>(vbase+(half*vtiles+dt)*tile_bytes);
                        acc[dt] = xmx::dpas<8,8,float>(acc[dt],b,prob);
                        if constexpr (!Fast) {
                            auto bl = es::slm_block_load<hf,256>(vlo+(half*vtiles+dt)*tile_bytes);
                            acc[dt] = xmx::dpas<8,8,float>(acc[dt],bl,prob);
                            acc[dt] = xmx::dpas<8,8,float>(acc[dt],b,prob_lo);
                        }
                    }
                }
                es::barrier();
            }
#pragma unroll
            for (int r = 0; r < 8; ++r) {
                if (m0+r >= n) break;
                float* dst = out + (size_t(begin+m0+r)*heads+head)*96 + oh*48;
                const float inv = 1.f/sum[r];
#pragma unroll
                for (int dt = 0; dt < vtiles; ++dt)
                    es::block_store(dst+dt*16,acc[dt].template select<16,1>(r*16).read()*inv);
            }
        }
    }
};
#endif

inline void attention(sycl::queue& q, const float* query, const float* key, const float* value, float* out,
                      int n, const int32_t* offsets, const int32_t* lens, const int32_t* qbases, int segments,
                      int query_groups) {
#ifndef B70_XE_LPG
    if (xmx_enabled()) {
        const auto range = sycl::nd_range<2>({size_t(query_groups)*8,size_t(16)},{8,1});
        const float scale = 1.f/std::sqrt(96.f);
        if (::b70::vit_fast_fp16_enabled())
            q.parallel_for(range, SegmentAttentionXmx<true>{{},query,key,value,out,offsets,lens,qbases,segments,16,scale});
        else
            q.parallel_for(range, SegmentAttentionXmx<false>{{},query,key,value,out,offsets,lens,qbases,segments,16,scale});
        return;
    }
#else
    (void)qbases;
#endif
    q.parallel_for(flat(size_t(n)*16,64), SegmentAttentionSimt{{},query,key,value,out,offsets,lens,n,16,96,segments,
                                                               1.f/std::sqrt(96.f)});
}
} // namespace detail

class MuseVisionEncoder {
public:
    struct Matrix { const uint8_t* data = nullptr; uint32_t type = 0; };
    struct Block {
        const float *ln1w,*ln1b,*ln2w,*ln2b,*qb,*kb,*vb,*ob,*upb,*downb;
        Matrix wq,wk,wv,wo,up,down;
    };

    MuseVisionEncoder(DeviceContext& device, const std::string& path) : dc(device), q(device.q) {
        if (!q.is_in_order()) throw std::invalid_argument("Muse vision: queue must be in-order");
        MuseProjectorHeader gg(path);
        cfg = validate_mmproj(gg);
        max_tokens = configured_max_tokens();
        max_patches = max_tokens * 4;
        weight_bytes = projector_weight_bytes(gg);
        std::vector<uint8_t> stage(size_t(8)<<20);
        auto put = [&](const void* src, size_t bytes) -> const uint8_t* {
            auto* dst = dc.alloc_dev<uint8_t>(bytes);
            dc.upload_bytes_staged(dst, static_cast<const uint8_t*>(src), bytes, stage);
            return dst;
        };
        auto f32 = [&](const std::string& name) -> const float* {
            const auto& t = gg.tensors.at(name);
            return reinterpret_cast<const float*>(put(t.host_ptr,t.nbytes));
        };
        auto matrix = [&](const std::string& name) {
            const auto& t = gg.tensors.at(name);
            return Matrix{put(t.host_ptr,t.nbytes),t.type};
        };
        const auto& p0 = gg.tensors.at("v.patch_embd.weight"), &p1 = gg.tensors.at("v.patch_embd.weight.1");
        std::span<const float> s0{reinterpret_cast<const float*>(p0.host_ptr),p0.nbytes/4};
        std::span<const float> s1{reinterpret_cast<const float*>(p1.host_ptr),p1.nbytes/4};
        const auto summed = sum_temporal_patch_conv(s0,s1);
        patch = Matrix{put(summed.data(),summed.size()*4),GGML_F32};
        const auto& pt = gg.tensors.at("v.position_embd.weight");
        pos_table.assign(reinterpret_cast<const float*>(pt.host_ptr),
                         reinterpret_cast<const float*>(pt.host_ptr)+pt.nbytes/4);
        pre_w=f32("v.pre_ln.weight"); pre_b=f32("v.pre_ln.bias");
        post_w=f32("v.post_ln.weight"); post_b=f32("v.post_ln.bias");
        blocks.resize(50);
        for (int l=0;l<50;++l) {
            const std::string p="v.blk."+std::to_string(l)+".";
            Block& b=blocks[l];
            b.ln1w=f32(p+"ln1.weight"); b.ln1b=f32(p+"ln1.bias");
            b.wq=matrix(p+"attn_q.weight"); b.qb=f32(p+"attn_q.bias");
            b.wk=matrix(p+"attn_k.weight"); b.kb=f32(p+"attn_k.bias");
            b.wv=matrix(p+"attn_v.weight"); b.vb=f32(p+"attn_v.bias");
            b.wo=matrix(p+"attn_out.weight"); b.ob=f32(p+"attn_out.bias");
            b.ln2w=f32(p+"ln2.weight"); b.ln2b=f32(p+"ln2.bias");
            b.up=matrix(p+"ffn_up.weight"); b.upb=f32(p+"ffn_up.bias");
            b.down=matrix(p+"ffn_down.weight"); b.downb=f32(p+"ffn_down.bias");
        }
        mm0=matrix("mm.0.weight"); mm1=matrix("mm.1.weight"); mm2=matrix("mm.2.weight");
        meta=dc.alloc_dev<int32_t>(metadata_ints(max_patches));
        sp=meta; inv=sp+max_patches; pw=inv+max_patches; ph=pw+max_patches; ds=ph+max_patches;
        so=ds+max_patches; sl=so+max_patches+1; sq=sl+max_patches+1;
        global_off=so+max_patches; global_len=sl+max_patches; global_q=sq+max_patches;
        allocate_scratch(std::min(max_patches,4096));
        q.wait_and_throw();
        Sha256 sh;
        sh.update(&gg.file.size,sizeof(gg.file.size));
        sh.update(pos_table.data(),std::min<size_t>(pos_table.size()*4,1u<<16));
        const auto base=sh.digest();
        for (int x=0;x<2;++x) for (int f=0;f<2;++f) {
            Sha256 tag;
            tag.update(base.data(),base.size());
            const std::string mode="B70_VIT_XMX="+std::to_string(x)+";B70_VIT_FAST_FP16="+std::to_string(f);
            tag.update(mode.data(),mode.size());
            identities[x][f]=tag.digest();
        }
    }

    int encode(const uint8_t* rgb, size_t rgb_len, int w, int h, std::vector<float>& out_host_rows) {
        const auto t0=std::chrono::steady_clock::now();
        const Geometry geo=plan_geometry(w,h,max_tokens);
        if (!rgb || rgb_len!=geo.rgb_bytes) throw std::invalid_argument("Muse vision: RGB byte count mismatch");
        ensure_scratch(geo.patches);
        const GridPlan plan=build_grid_plan(geo.gw,geo.gh);
        auto resized=preprocess_rgb_stretch_lanczos({rgb,rgb_len},w,h,geo.rw,geo.rh,cfg);
        std::vector<float> planar(resized.size());
        const size_t plane=size_t(geo.rw)*geo.rh;
        for (size_t i=0;i<plane;++i) for (int c=0;c<3;++c) planar[size_t(c)*plane+i]=resized[i*3+c];
        auto positions=interpolate_pos_embd(pos_table,geo.gw,geo.gh);
        q.memcpy(d_planar,planar.data(),planar.size()*4);
        q.memcpy(d_x,positions.data(),positions.size()*4);
        q.memcpy(sp,plan.sp_perm.data(),plan.n_tok*4);
        q.memcpy(inv,plan.inv_perm.data(),plan.n_tok*4);
        q.memcpy(pw,plan.pos_w.data(),plan.n_tok*4);
        q.memcpy(ph,plan.pos_h.data(),plan.n_tok*4);
        q.memcpy(ds,plan.ds_perm.data(),plan.n_tok*4);
        q.memcpy(so,plan.sp_window_offsets.data(),plan.sp_window_offsets.size()*4);
        q.memcpy(sl,plan.sp_window_lens.data(),plan.sp_window_lens.size()*4);
        std::vector<int32_t> qgroups(plan.sp_window_lens.size()+1,0);
        for (size_t i=0;i<plan.sp_window_lens.size();++i)
            qgroups[i+1]=qgroups[i]+(plan.sp_window_lens[i]+63)/64;
        q.memcpy(sq,qgroups.data(),qgroups.size()*4);
        const int32_t global_zero=0, global_count=plan.n_tok, global_groups=(plan.n_tok+63)/64;
        q.memcpy(global_off,&global_zero,4);
        q.memcpy(global_len,&global_count,4);
        q.memcpy(global_q,&global_zero,4);
        q.wait_and_throw();
        q.parallel_for(detail::flat(size_t(plan.n_tok)*588),
                       detail::PatchifyKernel{{},d_planar,d_pix,geo.rw,geo.gw,geo.gh});
        detail::gemm(q,patch.type,patch.data,d_pix,d_x,nullptr,1536,588,plan.n_tok,true,false);
        layer_norm(d_x,pre_w,pre_b,d_xn,plan.n_tok);
        gather(d_xn,d_x,sp,plan.n_tok);
        for (int l=0;l<50;++l) {
            const Block& b=blocks[l];
            layer_norm(d_x,b.ln1w,b.ln1b,d_xn,plan.n_tok);
            detail::gemm(q,b.wq.type,b.wq.data,d_xn,d_q,b.qb,1536,1536,plan.n_tok);
            detail::gemm(q,b.wk.type,b.wk.data,d_xn,d_k,b.kb,1536,1536,plan.n_tok);
            detail::gemm(q,b.wv.type,b.wv.data,d_xn,d_v,b.vb,1536,1536,plan.n_tok);
            detail::rope2d(q,d_q,pw,ph,plan.n_tok); detail::rope2d(q,d_k,pw,ph,plan.n_tok);
            if (is_global_layer(l))
                detail::attention(q,d_q,d_k,d_v,d_att,plan.n_tok,global_off,global_len,global_q,1,global_groups);
            else
                detail::attention(q,d_q,d_k,d_v,d_att,plan.n_tok,so,sl,sq,int(plan.sp_window_lens.size()),qgroups.back());
            detail::gemm(q,b.wo.type,b.wo.data,d_att,d_x,b.ob,1536,1536,plan.n_tok,true,false);
            layer_norm(d_x,b.ln2w,b.ln2b,d_xn,plan.n_tok);
            detail::gemm(q,b.up.type,b.up.data,d_xn,d_ff,b.upb,8960,1536,plan.n_tok,false,true);
            detail::gemm(q,b.down.type,b.down.data,d_ff,d_x,b.downb,1536,8960,plan.n_tok,true,false);
        }
        gather(d_x,d_xn,inv,plan.n_tok);
        layer_norm(d_xn,post_w,post_b,d_x,plan.n_tok);
        q.parallel_for(detail::flat(size_t(plan.n_tok)*1536),
                       detail::PixelShuffleKernel{{},d_x,d_q,ds,plan.n_tok});
        detail::gemm(q,mm0.type,mm0.data,d_q,d_ff,nullptr,4096,6144,plan.n_out,false,true);
        detail::gemm(q,mm1.type,mm1.data,d_ff,d_q,nullptr,4096,4096,plan.n_out,false,true);
        detail::gemm(q,mm2.type,mm2.data,d_q,d_out,nullptr,6656,4096,plan.n_out,false,false);
        out_host_rows.resize(size_t(plan.n_out)*6656);
        q.memcpy(out_host_rows.data(),d_out,out_host_rows.size()*4).wait_and_throw();
        last_s=std::chrono::duration<double>(std::chrono::steady_clock::now()-t0).count();
        return plan.n_out;
    }

    const std::array<uint8_t,32>& projector_identity() const {
#ifdef B70_XE_LPG
        return identities[0][0];
#else
        return identities[detail::xmx_enabled()?1:0][::b70::vit_fast_fp16_enabled()?1:0];
#endif
    }
    size_t device_bytes() const { return weight_bytes+scratch_bytes+metadata_ints(max_patches)*4; }
    int max_picture_rows() const { return max_tokens; }
    double last_seconds() const { return last_s; }

private:
    DeviceContext& dc;
    sycl::queue& q;
    MuseVisionConfig cfg;
    int max_tokens=0,max_patches=0,capacity=0;
    size_t weight_bytes=0,scratch_bytes=0;
    double last_s=0;
    Matrix patch,mm0,mm1,mm2;
    std::vector<Block> blocks;
    std::vector<float> pos_table;
    const float *pre_w,*pre_b,*post_w,*post_b;
    int32_t *meta,*sp,*inv,*pw,*ph,*ds,*so,*sl,*sq,*global_off,*global_len,*global_q;
    float *storage=nullptr,*d_pix,*d_x,*d_xn,*d_q,*d_k,*d_v,*d_att,*d_ff,*d_out,*d_planar;
    std::array<std::array<std::array<uint8_t,32>,2>,2> identities{};

    void allocate_scratch(int patches) {
        storage=dc.alloc_dev<float>(scratch_floats(patches));
        scratch_bytes=scratch_floats(patches)*4; capacity=patches;
        float* p=storage;
        auto take=[&](int width) { float* r=p; p+=size_t(patches)*width; return r; };
        d_x=take(1536); d_xn=take(1536); d_q=take(1536); d_k=take(1536); d_v=take(1536); d_att=take(1536);
        d_ff=take(8960); d_out=take(1664);
        d_pix=d_ff; d_planar=d_out;
    }
    void ensure_scratch(int patches) {
        if (patches<=capacity) return;
        if (patches>max_patches) throw std::invalid_argument("Muse vision: image exceeds B70_MUSE_VISION_MAX_TOKENS");
        q.wait_and_throw();
        const size_t old=scratch_bytes, next=scratch_floats(patches)*4;
        const size_t free=dc.dev.get_info<sycl::ext::intel::info::device::free_memory>();
        const size_t reserve=dc.total_mem()-dc.vram_limit()+size_t(256<<20);
        const size_t available=free>reserve?free-reserve:0;
        if (next>available) throw std::runtime_error("Muse vision: insufficient free VRAM for lazy scratch growth");
        float* previous=storage;
        allocate_scratch(patches);
        auto it=std::find(dc.allocs.begin(),dc.allocs.end(),previous);
        if (it==dc.allocs.end()) throw std::logic_error("Muse vision: scratch allocation registry mismatch");
        dc.allocs.erase(it); dc.total_vram_bytes-=old; sycl::free(previous,dc.ctx);
    }
    void layer_norm(const float* x,const float* w,const float* b,float* y,int n) {
        detail::layer_norm(q,x,w,b,y,n);
    }
    void gather(const float* x,float* y,const int32_t* perm,int n) {
        q.parallel_for(detail::flat(size_t(n)*1536),detail::GatherKernel{{},x,y,perm,n,1536});
    }
};
#endif
} // namespace b70::muse::vision
