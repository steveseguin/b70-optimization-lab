#pragma once
// Muse Glimmer 1.5 native vision encoder. Host helpers remain usable in
// B70_SHARED_HOST_ONLY; device code intentionally shares no ViT/GEMV header.
#include "muse_glimmer_vision_host.hpp"

#include <cstdio>
#include <cstdlib>
#include <type_traits>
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

// Every index table of one picture, packed for a single upload. The members
// are positions in data. It ends with the one-segment offset, length and
// query base used by the global layers.
struct IndexTables {
    std::vector<int32_t> data;
    size_t sp, inv, pos_w, pos_h, ds, offsets, lens, qbases, global_offset, global_len, global_qbase;
    int query_groups;
};
inline IndexTables build_index_tables(const GridPlan& plan) {
    IndexTables t;
    const size_t windows = plan.sp_window_lens.size();
    t.data.reserve(size_t(plan.n_tok) * 5 + windows * 3 + 4);
    auto add = [&](const std::vector<int32_t>& v) {
        const size_t at = t.data.size();
        t.data.insert(t.data.end(), v.begin(), v.end());
        return at;
    };
    std::vector<int32_t> qbases(windows + 1, 0);
    for (size_t i = 0; i < windows; ++i) qbases[i+1] = qbases[i] + (plan.sp_window_lens[i] + 63) / 64;
    t.query_groups = qbases.back();
    t.sp = add(plan.sp_perm);
    t.inv = add(plan.inv_perm);
    t.pos_w = add(plan.pos_w);
    t.pos_h = add(plan.pos_h);
    t.ds = add(plan.ds_perm);
    t.offsets = add(plan.sp_window_offsets);
    t.lens = add(plan.sp_window_lens);
    t.qbases = add(qbases);
    t.global_offset = t.global_qbase = add({0});
    t.global_len = add({plan.n_tok});
    return t;
}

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

namespace detail {
// Round the number of work-items up to a whole work-group in each axis.
constexpr size_t tile_grid(size_t count, size_t tile, size_t group) {
    return (count + tile * group - 1) / (tile * group) * group;
}

constexpr bool use_two_rblocks(int rows, int n) {
    return rows >= 32 && (size_t(rows) / 32) * ((size_t(n) + 15) / 16) >= 1024;
}

// Tile order [row/16][k/32]. Each field runs across 16 channels.
struct PackedQ4_1Tile16x32 {
    uint16_t d[16], m[16];
    uint32_t qwords[2][2][16]; // half, group of eight nibbles, channel
};
struct PackedQ8_0Tile16x32 {
    uint16_t d[16];
    uint16_t pairs[2][8][16]; // half, K pair, channel
};
static_assert(sizeof(PackedQ4_1Tile16x32) == 320 && sizeof(PackedQ8_0Tile16x32) == 544);

inline void pack_vnni_tile16(uint32_t type, const uint8_t* src, int rows, int cols,
                             std::vector<uint8_t>& dst) {
    if (!src || rows <= 0 || rows % 16 || cols <= 0 || cols % 32 ||
        (type != GGML_Q4_1 && type != GGML_Q8_0))
        throw std::invalid_argument("Muse ViT pack dimensions or type");
    const size_t blocks = size_t(cols) / 32;
    const size_t stride = blocks * (type == GGML_Q4_1 ? 20 : 34);
    if (size_t(rows) > dst.max_size() / stride) throw std::length_error("Muse ViT pack size");
    dst.resize(size_t(rows) * stride);
    auto* out = dst.data();
    for (int r = 0; r < rows; r += 16) {
        const auto* base = src + size_t(r) * stride;
        for (size_t k = 0; k < blocks; ++k) {
            if (type == GGML_Q4_1) {
                PackedQ4_1Tile16x32 tile;
                for (int c = 0; c < 16; ++c) {
                    const auto* p = base + c * stride + k * 20;
                    std::memcpy(&tile.d[c], p, 2);
                    std::memcpy(&tile.m[c], p + 2, 2);
                    for (int g = 0; g < 2; ++g) {
                        // GGML stores K and K+16 in the same byte. Compact
                        // eight adjacent low or high nibbles into a word.
                        uint64_t v;
                        std::memcpy(&v, p + 4 + 8*g, 8);
                        for (int h = 0; h < 2; ++h) {
                            uint64_t a = (v >> (4*h)) & 0x0f0f0f0f0f0f0f0fULL;
                            a = (a | (a >> 4)) & 0x00ff00ff00ff00ffULL;
                            a = (a | (a >> 8)) & 0x0000ffff0000ffffULL;
                            tile.qwords[h][g][c] = uint32_t(a | (a >> 16));
                        }
                    }
                }
                std::memcpy(out, &tile, sizeof(tile));
                out += sizeof(tile);
            } else {
                PackedQ8_0Tile16x32 tile;
                for (int c = 0; c < 16; ++c) {
                    const auto* p = base + c * stride + k * 34;
                    std::memcpy(&tile.d[c], p, 2);
                    for (int h = 0; h < 2; ++h)
                        for (int j = 0; j < 8; ++j)
                            std::memcpy(&tile.pairs[h][j][c], p + 2 + h*16 + j*2, 2);
                }
                std::memcpy(out, &tile, sizeof(tile));
                out += sizeof(tile);
            }
        }
    }
}

// Round the exponent to float first, as in the generic pow path.
inline constexpr float inv_freq[24] = {
    1.f, 0.681292057f, 0.4641588628f, 0.3162277639f,
    0.2154434621f, 0.1467799395f, 0.1000000015f, 0.06812921166f,
    0.04641588405f, 0.0316227749f, 0.02154434845f, 0.01467799116f,
    0.009999999776f, 0.006812919397f, 0.004641589709f, 0.00316227763f,
    0.002154434333f, 0.001467799535f, 0.001000000047f, 0.0006812919164f,
    0.0004641589767f, 0.0003162277571f, 0.0002154434333f, 0.0001467799593f
};

inline bool vector_norm(int width, const float* x, const float* w, const float* b, float* y) {
    return width % 64 == 0 &&
           ((uintptr_t(x) | uintptr_t(w) | uintptr_t(b) | uintptr_t(y)) & 15) == 0;
}

#ifndef B70_XE_LPG
// Chebyshev interpolation at first-kind roots, converted to power form.
// Fit erf(a)/a - 1 in a² on [0, 1.25²] and erfc(a) in a - 2.625
// on [1.25, 4]. Keeping the small correction separate limits rounding
// error near zero. Share every coefficient and operation with the CPU gate.
template<class V>
[[gnu::always_inline]] inline V vision_erf(V z) {
    V a;
    if constexpr (std::is_same_v<V, float>) a = std::min(std::abs(z), 4.f);
    else {
        a = z;
        a.merge(-z, z < 0.f);
        a.merge(4.f, a > 4.f);
    }
    const V s = a * a, t = a - 2.625f;
    V small = -8.1827508325e-08f;
    small = small * s + (1.4071301848e-06f);
    small = small * s + (-1.4513412680e-05f);
    small = small * s + (1.2011215586e-04f);
    small = small * s + (-8.5453648353e-04f);
    small = small * s + (5.2238553762e-03f);
    small = small * s + (-2.6866141707e-02f);
    small = small * s + (1.1283791065e-01f);
    small = small * s + (-3.7612637877e-01f);
    small = small * s + (1.2837916613e-01f);
    V tail = -7.9715904988e-09f;
    tail = tail * t + (-7.4462931821e-08f);
    tail = tail * t + (3.6667478298e-07f);
    tail = tail * t + (3.4643755953e-07f);
    tail = tail * t + (-4.3119061957e-06f);
    tail = tail * t + (7.3084479482e-06f);
    tail = tail * t + (1.0489280612e-05f);
    tail = tail * t + (-7.4639319791e-05f);
    tail = tail * t + (1.5249755234e-04f);
    tail = tail * t + (-3.4201355447e-05f);
    tail = tail * t + (-6.8083114456e-04f);
    tail = tail * t + (2.2466718219e-03f);
    tail = tail * t + (-4.2178872973e-03f);
    tail = tail * t + (5.4143234156e-03f);
    tail = tail * t + (-4.8904260620e-03f);
    tail = tail * t + (3.0131700914e-03f);
    tail = tail * t + (-1.1478750966e-03f);
    tail = tail * t + (2.0537576347e-04f);
    V result = a + a * small;
    if constexpr (std::is_same_v<V, float>) {
        if (a > 1.25f) result = 1.f - tail;
        if (a >= 4.f) result = 1.f;
        return z < 0.f ? -result : result;
    } else {
        result.merge(1.f - tail, a > 1.25f);
        result.merge(1.f, a >= 4.f);
        result.merge(-result, z < 0.f);
        return result;
    }
}

template<class V>
[[gnu::always_inline]] inline V vision_gelu(V v) {
    return 0.5f * v * (1.f + vision_erf(v * 0.7071067811865475f));
}
#endif
} // namespace detail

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
#ifndef B70_XE_LPG
            sycl::ext::intel::experimental::grf_size<128>,
#endif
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

template<uint32_t Type>
inline const uint8_t* packed_block(const uint8_t* w, int row, int col, int cols) {
    static_assert(Type == GGML_Q4_1 || Type == GGML_Q8_0);
    constexpr size_t bytes = Type == GGML_Q4_1 ? sizeof(PackedQ4_1Tile16x32) : sizeof(PackedQ8_0Tile16x32);
    return w + (size_t(row / 16) * (cols / 32) + col / 32) * bytes;
}

template<uint32_t Type>
inline float weight_at_packed(const uint8_t* w, int row, int col, int cols) {
    const auto* tile = packed_block<Type>(w, row, col, cols);
    const int c = row % 16, k = col % 32;
    const auto* hdr = reinterpret_cast<const uint16_t*>(tile);
    const float scale = fp16_bits(hdr[c]);
    if constexpr (Type == GGML_Q4_1) {
        const auto word = reinterpret_cast<const uint32_t*>(tile + 64)[(k / 8) * 16 + c];
        return scale * int((word >> (4 * (k % 8))) & 15u) + fp16_bits(hdr[16 + c]);
    } else {
        const auto* qs = reinterpret_cast<const int8_t*>(tile + 32);
        return scale * float(qs[(k / 2) * 32 + c * 2 + k % 2]);
    }
}

#ifndef B70_XE_LPG
template<uint32_t Type, bool Fast, bool Packed = false, int RBlocks = 1>
struct GemmXmx : EsimdProps {
    static constexpr bool f32 = Type == GGML_F32;
    static constexpr bool one_pass = Fast && !f32;
    static constexpr int m_tiles = f32 ? 1 : 2;
    static constexpr int r_blocks = RBlocks;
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
        const int r0 = int(it.get_global_id(0)) * (16 * r_blocks);
        const int m0 = int(it.get_global_id(1)) * (8 * m_tiles);
        if (r0 >= rows || m0 >= n) return;
        const bool has_r1 = r0 + 16 < rows;
        es::simd<float, 128> acc[r_blocks][m_tiles];
#pragma unroll
        for (int rb = 0; rb < r_blocks; ++rb) {
#pragma unroll
            for (int mt = 0; mt < m_tiles; ++mt) acc[rb][mt] = 0.f;
        }
        const unsigned xp = unsigned(cols * sizeof(float)) - 1;

        if constexpr (!f32) {
            constexpr bool q4 = Type == GGML_Q4_1, bf16 = Type == GGML_BF16;
            constexpr int step = bf16 ? 16 : 32;
            constexpr unsigned bytes = q4 ? 20 : 34;
            const unsigned stride = unsigned(cols / 32) * bytes;
            const es::simd<uint32_t, 16> row_off(0u, stride);
            const unsigned wp = unsigned(cols * sizeof(uint16_t)) - 1;
            for (int k0 = 0; k0 < cols; k0 += step) {
                // Keep packed Q4 words and scales across the two K halves.
                es::simd<float, 16> scale[r_blocks], offset[r_blocks];
                es::simd<uint32_t, 16> qw[r_blocks][4];
                if constexpr (!bf16) {
#pragma unroll
                    for (int rb = 0; rb < r_blocks; ++rb) {
                        if (rb && !has_r1) continue;
                        const int r = r0 + rb * 16;
                        if constexpr (Packed) {
                            const auto* hdr = reinterpret_cast<const uint16_t*>(packed_block<Type>(w, r, k0, cols));
                            auto dm = es::block_load<uint16_t, q4 ? 32 : 16>(hdr);
                            auto halves = dm.template bit_cast_view<hf>();
                            scale[rb] = es::convert<float>(halves.template select<16, 1>(0).read());
                            if constexpr (q4)
                                offset[rb] = es::convert<float>(halves.template select<16, 1>(16).read());
                        } else if constexpr (q4) {
                            const auto* block = w + size_t(r) * stride + (k0 / 32) * bytes;
                            const auto* words = reinterpret_cast<const uint32_t*>(block);
                            const auto hdr = es::gather<uint32_t, 16>(words, row_off);
                            auto d = es::convert<uint16_t>(hdr & 0xffffu);
                            auto m = es::convert<uint16_t>(hdr >> 16);
                            scale[rb] = es::convert<float>(d.template bit_cast_view<hf>().read());
                            offset[rb] = es::convert<float>(m.template bit_cast_view<hf>().read());
#pragma unroll
                            for (int j = 0; j < 4; ++j)
                                qw[rb][j] = es::gather<uint32_t, 16>(words, row_off + uint32_t(4 + 4*j));
                        } else {
                            const auto* block = w + size_t(r) * stride + (k0 / 32) * bytes;
                            auto d = es::gather<uint16_t, 16>(reinterpret_cast<const uint16_t*>(block), row_off);
                            scale[rb] = es::convert<float>(d.template bit_cast_view<hf>().read());
                        }
                    }
                }
#pragma unroll
                for (int half = 0; half < step / 16; ++half) {
                    es::simd<bf, 128> ah[m_tiles], al[m_tiles];
#pragma unroll
                    for (int mt = 0; mt < m_tiles; ++mt)
                        load_x_tile(k0 + half * 16, m0 + mt * 8, xp, ah[mt], al[mt]);
                    // Both output blocks consume the same activation planes.
                    // Expand only one 16x16 weight tile at a time.
#pragma unroll
                    for (int rb = 0; rb < r_blocks; ++rb) {
                        if (rb && !has_r1) continue;
                        const int r = r0 + 16 * rb;
                        es::simd<bf, 256> bh, bl;
                        if constexpr (bf16) {
                            auto pairs = esx::lsc_load_2d<uint32_t, 8, 16, 1, true>(
                                reinterpret_cast<const uint32_t*>(w), wp, rows - 1, wp, k0 / 2, r);
                            bh = pairs.template bit_cast_view<bf>();
                        } else {
                            es::simd<uint32_t, 32> words;
                            es::simd<uint16_t, 128> pairs;
                            if constexpr (Packed) {
                                const auto* tile = packed_block<Type>(w, r, k0, cols);
                                if constexpr (q4) {
                                    words = es::block_load<uint32_t, 32>(
                                        reinterpret_cast<const uint32_t*>(tile + 64 + half * 128));
                                } else {
                                    // 544-byte tiles guarantee 32-byte alignment (block_load needs 4 B).
                                    const auto* p = reinterpret_cast<const uint16_t*>(tile + 32 + half * 256);
                                    pairs.template select<64, 1>(0) = es::block_load<uint16_t, 64>(p);
                                    pairs.template select<64, 1>(64) = es::block_load<uint16_t, 64>(p + 64);
                                }
                            }
#pragma unroll
                            for (int p = 0; p < 8; ++p) {
                                es::simd<int32_t, 16> pair;
                                if constexpr (!q4 && Packed) {
                                    pair = es::convert<int32_t>(pairs.template select<16, 1>(p * 16).read());
                                } else if constexpr (!q4) {
                                    const auto* block = w + size_t(r) * stride + (k0 / 32) * bytes;
                                    pair = es::convert<int32_t>(es::gather<uint16_t, 16>(
                                        reinterpret_cast<const uint16_t*>(block),
                                        row_off + uint32_t(2 + half * 16 + 2 * p)));
                                }
#pragma unroll
                                for (int j = 0; j < 2; ++j) {
                                    es::simd<float, 16> v;
                                    if constexpr (q4) {
                                        es::simd<uint32_t, 16> q;
                                        if constexpr (Packed) {
                                            const auto word = words.template select<16, 1>((p / 4) * 16).read();
                                            q = (word >> (8 * (p % 4) + 4 * j)) & 15u;
                                        } else {
                                            const unsigned shift = 4 * half + 16 * (p % 2) + 8 * j;
                                            q = (qw[rb][p / 2] >> shift) & 15u;
                                        }
                                        v = es::convert<float>(q) * scale[rb] + offset[rb];
                                    } else {
                                        v = es::convert<float>((pair << (24 - 8 * j)) >> 24) * scale[rb];
                                    }
                                    const auto hi = es::convert<bf>(v);
                                    bh.template select<16, 2>(p * 32 + j) = hi;
                                    if constexpr (!one_pass)
                                        bl.template select<16, 2>(p * 32 + j) = es::convert<bf>(v - es::convert<float>(hi));
                                }
                            }
                        }
#pragma unroll
                        for (int mt = 0; mt < m_tiles; ++mt) {
                            if constexpr (bf16) dpas_x(acc[rb][mt], bh, ah[mt], al[mt]);
                            else dpas_wx(acc[rb][mt], bh, bl, ah[mt], al[mt]);
                        }
                    }
                }
            }
        } else {
            // LSC 2D uses a 64-byte aligned surface and a multiple-of-16
            // byte pitch on Xe2/BMG. The 588-column patch has 36 full tiles and a tail.
            const bool aligned = ((uintptr_t(w) | uintptr_t(x)) & 63) == 0 && cols % 4 == 0;
            for (int k0 = 0; k0 < cols; k0 += 16) {
                const bool full = aligned && k0 + 16 <= cols;
                es::simd<bf, 128> ah, al;
                if (full) {
                    load_x_tile(k0, m0, xp, ah, al);
                } else {
                    es::simd<float, 128> a = 0.f;
#pragma unroll
                    for (int m = 0; m < 8; ++m) {
                        if (m0 + m >= n) break;
#pragma unroll
                        for (int j = 0; j < 16; ++j)
                            if (k0 + j < cols) a[m*16+j] = x[size_t(m0 + m)*cols + k0+j];
                    }
                    ah = es::convert<bf>(a);
                    al = es::convert<bf>(a - es::convert<float>(ah));
                }
#pragma unroll
                for (int rb = 0; rb < r_blocks; ++rb) {
                    if (rb && !has_r1) continue;
                    const int r = r0 + rb * 16;
                    es::simd<bf, 256> bh, bl;
#pragma unroll
                    for (int half = 0; half < 2; ++half) {
                        const int k = k0 + half * 8;
                        es::simd<float, 128> f = 0.f;
                        if (full) {
                            f = esx::lsc_load_2d<float, 8, 16, 1, true>(
                                reinterpret_cast<const float*>(w), xp, rows - 1, xp, k, r);
                        } else {
#pragma unroll
                            for (int j = 0; j < 8; ++j) {
                                if (k + j >= cols) break;
#pragma unroll
                                for (int c = 0; c < 16; ++c)
                                    f[j*16+c] = weight_at<Type>(w, r+c, k+j, cols);
                            }
                        }
                        // Transposed [K][channel] -> DPAS [K/2][channel][2].
                        auto high = es::convert<bf>(f);
                        auto low = es::convert<bf>(f - es::convert<float>(high));
#pragma unroll
                        for (int j = 0; j < 8; ++j) {
                            const int offset = half*128 + (j/2)*32 + j%2;
                            bh.template select<16, 2>(offset) = high.template select<16, 1>(j*16);
                            bl.template select<16, 2>(offset) = low.template select<16, 1>(j*16);
                        }
                    }
                    dpas_wx(acc[rb][0], bh, bl, ah, al);
                }
            }
        }

#pragma unroll
        for (int rb = 0; rb < r_blocks; ++rb) {
            if (rb && !has_r1) continue;
            const int r = r0 + 16 * rb;
            es::simd<float, 16> bv = 0.f;
            if (bias) bv = es::block_load<float, 16>(bias + r);
#pragma unroll
            for (int mt = 0; mt < m_tiles; ++mt) {
#pragma unroll
                for (int m = 0; m < 8; ++m) {
                    const int token = m0 + mt * 8 + m;
                    if (token >= n) break;
                    float* dst = y + size_t(token) * rows + r;
                    auto v = acc[rb][mt].template select<16, 1>(m * 16).read() + bv;
                    if (gelu) v = vision_gelu(v);
                    if (add_to_y) v += es::block_load<float, 16>(dst);
                    es::block_store(dst, v);
                }
            }
        }
    }
};
#endif

template<uint32_t Type, bool Packed = false>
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
        for (int k = 0; k < cols; ++k) {
            float v;
            if constexpr (Packed) v = weight_at_packed<Type>(w, r, k, cols);
            else v = weight_at<Type>(w, r, k, cols);
            acc += v * x[size_t(m) * cols + k];
        }
        if (bias) acc += bias[r];
        if (gelu) acc = 0.5f * acc * (1.f + sycl::erf(acc * 0.7071067811865475f));
        float* dst = y + id;
        *dst = add_to_y ? *dst + acc : acc;
    }
};

template<uint32_t Type, bool Packed = false>
inline void gemm_t(sycl::queue& q, const uint8_t* w, const float* x, float* y, const float* bias,
                   int rows, int cols, int n, bool add, bool gelu, [[maybe_unused]] bool use_xmx) {
#ifndef B70_XE_LPG
    if (use_xmx) {
        constexpr bool is_f32 = (Type == GGML_F32);
        constexpr size_t wg_m = is_f32 ? 1 : 2;
        auto launch = [&]<int RBlocks>() {
            using Tile = GemmXmx<Type, false, Packed, RBlocks>;
            const sycl::nd_range<2> range({tile_grid(rows, 16 * RBlocks, 4),
                                           tile_grid(n, 8 * Tile::m_tiles, wg_m)}, {4, wg_m});
            if (::b70::vit_fast_fp16_enabled() && !is_f32)
                q.parallel_for(range, GemmXmx<Type, true, Packed, RBlocks>{
                    {}, w, x, y, bias, rows, cols, n, add, gelu});
            else
                q.parallel_for(range, Tile{{}, w, x, y, bias, rows, cols, n, add, gelu});
        };
        if (use_two_rblocks(rows, n)) launch.template operator()<2>();
        else launch.template operator()<1>();
        return;
    }
#endif
    q.parallel_for(flat(size_t(rows) * n), GemmSimt<Type, Packed>{{}, w, x, y, bias, rows, cols, n, add, gelu});
}

// encode() reads B70_VIT_XMX once and passes it down. Direct callers may omit it.
template<bool Packed = false>
inline void gemm(sycl::queue& q, uint32_t type, const uint8_t* w, const float* x, float* y, const float* bias,
                 int rows, int cols, int n, bool add = false, bool gelu = false, bool use_xmx = xmx_enabled()) {
    if (rows <= 0 || cols <= 0 || n <= 0 || rows % 16 ||
        ((type == GGML_Q4_1 || type == GGML_Q8_0) && cols % 32) ||
        (add && gelu))
        throw std::invalid_argument("Muse ViT GEMM dimensions");
    switch (type) {
        case GGML_Q4_1: return gemm_t<GGML_Q4_1, Packed>(q, w, x, y, bias, rows, cols, n, add, gelu, use_xmx);
        case GGML_Q8_0: return gemm_t<GGML_Q8_0, Packed>(q, w, x, y, bias, rows, cols, n, add, gelu, use_xmx);
        case GGML_BF16: return gemm_t<GGML_BF16>(q, w, x, y, bias, rows, cols, n, add, gelu, use_xmx);
        case GGML_F32: return gemm_t<GGML_F32>(q, w, x, y, bias, rows, cols, n, add, gelu, use_xmx);
        default: throw std::invalid_argument("Muse ViT GEMM weight type");
    }
}

inline void gemm_packed(sycl::queue& q, uint32_t type, const uint8_t* w, const float* x, float* y,
                        const float* bias, int rows, int cols, int n, bool add = false, bool gelu = false,
                        bool use_xmx = xmx_enabled()) {
    gemm<true>(q, type, w, x, y, bias, rows, cols, n, add, gelu, use_xmx);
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
        float* dst = y + size_t(row) * width;
        if (vector_norm(width, src, w, b, dst)) {
            using F4 = sycl::float4;
            const auto* in = reinterpret_cast<const F4*>(src);
            const auto* scale = reinterpret_cast<const F4*>(w);
            const auto* bias = reinterpret_cast<const F4*>(b);
            auto* out = reinterpret_cast<F4*>(dst);
            F4 sum4(0.f), var4(0.f);
            // Keep width=1536 (6 KiB row) L1-hot instead of caching 24 float4/lane
            // in GRFs, which spilled 960 B inside the unified AOT link.
            const int vecs = width / 4;
            for (int i = lane; i < vecs; i += 16) sum4 += in[i];
            const float sum = (sum4.x() + sum4.y()) + (sum4.z() + sum4.w());
            const float mean = sycl::reduce_over_group(sg, sum, sycl::plus<float>()) / width;
            for (int i = lane; i < vecs; i += 16) {
                const F4 d = in[i] - mean;
                var4 += d * d;
            }
            const float var = (var4.x() + var4.y()) + (var4.z() + var4.w());
            const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, var, sycl::plus<float>()) / width + eps);
            for (int i = lane; i < vecs; i += 16)
                out[i] = (in[i] - mean) * inv * scale[i] + bias[i];
            return;
        }
        float sum = 0.f;
        for (int i = lane; i < width; i += 16) sum += src[i];
        const float mean = sycl::reduce_over_group(sg, sum, sycl::plus<float>()) / width;
        float var = 0.f;
        for (int i = lane; i < width; i += 16) { const float d = src[i] - mean; var += d*d; }
        const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, var, sycl::plus<float>()) / width + eps);
        for (int i = lane; i < width; i += 16) dst[i] = (src[i] - mean) * inv * w[i] + b[i];
    }
};
inline void layer_norm(sycl::queue& q, const float* x, const float* w, const float* b, float* y,
                       int rows, int width = 1536, float eps = 1e-5f) {
    q.parallel_for(sycl::nd_range<1>(size_t(rows) * 16, 16), LayerNormKernel{{}, x,w,b,y,rows,width,eps});
}

// Pixels to [token][channel][14][14]. src is planar CHW, or HWC exactly as the
// resize step writes it. Both paths only copy, so they agree bit for bit.
struct PatchifyKernel : Props {
    const float* src;
    float* out;
    int rw, gw, gh;
    bool interleaved = false;
    void operator()(sycl::nd_item<1> it) const {
        const size_t id = it.get_global_linear_id(), count = size_t(gw) * gh * 588;
        if (id >= count) return;
        const int k = int(id % 588), token = int(id / 588);
        const int c = k / 196, p = k % 196, py = p / 14, px = p % 14;
        const int x = token % gw, y = token / gw;
        const size_t pixel = size_t(y * 14 + py) * rw + x * 14 + px;
        out[id] = src[interleaved ? pixel * 3 + c : size_t(c) * rw * (gh * 14) + pixel];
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
        const float freq = hd == 96 && theta == 10000.f ? inv_freq[pair]
                                                        : sycl::pow(theta, -2.f * pair / float(half));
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
                      [[maybe_unused]] int query_groups, [[maybe_unused]] bool use_xmx = xmx_enabled()) {
#ifndef B70_XE_LPG
    if (use_xmx) {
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

// Two pinned 4 MiB slots for device-to-host copies, allocated on first use.
// The owner must keep the queue idle when this is destroyed. A failed
// allocation is reported once, then read_rows copies without the ring.
struct PinnedRing {
    static constexpr size_t slot = (size_t(4) << 20) / sizeof(float);
    sycl::context ctx;
    float* data = nullptr;
    bool failed = false;
    explicit PinnedRing(sycl::context c) : ctx(std::move(c)) {}
    PinnedRing(const PinnedRing&) = delete;
    PinnedRing& operator=(const PinnedRing&) = delete;
    ~PinnedRing() {
        try { if (data) sycl::free(data, ctx); } catch (...) {}
    }
    float* get(sycl::queue& q) {
        return get_with([&] { return sycl::malloc_host<float>(2 * slot, q); });
    }
    // Separate from get() so that tests can make the allocation fail.
    template<class Alloc> float* get_with(Alloc alloc) {
        if (data || failed) return data;
        const char* why = "null pointer";
        try {
            data = alloc();
        } catch (const sycl::exception& e) {
            if (e.code() != sycl::errc::memory_allocation) throw;
            why = "memory_allocation";
        } catch (const std::bad_alloc&) {
            why = "bad_alloc";
        }
        failed = !data; // do not retry on every picture
        if (failed) std::fprintf(stderr, "[Muse vision] pinned D2H ring unavailable (%s), using pageable copies\n", why);
        return data;
    }
};

// Leave no copy into the ring in flight, also when an exception unwinds.
struct RingCopies {
    sycl::event ready[2];
    ~RingCopies() { for (auto& e : ready) try { e.wait(); } catch (...) {} }
};

// Replace out with n device floats. Both paths size out while the GPU is still
// busy: faulting in a fresh 26 MiB vector costs more than copying it, and
// doing that after the ViT finished made an 896x896 picture 1% slower. With a
// ring, the CPU then empties one slot while the other fills. The ring is opt-in
// (B70_MUSE_VIT_PINNED_D2H=1): into a reused vector it measured from 39% less
// to 36% more time than the plain copy, depending on the process. Do not widen
// it to one full-size pinned buffer: reading 104 MiB back from cold DRAM is
// about 3x slower than the plain copy on B70 (W24I --transfer).
inline void read_rows(sycl::queue& q, const float* src, size_t n, std::vector<float>& out, PinnedRing* ring) {
    if (!n) { out.clear(); return; }
    float* stage = ring ? ring->get(q) : nullptr;
    if (!stage) {
        out.resize(n);
        q.memcpy(out.data(), src, n * sizeof(float)).wait_and_throw();
        return;
    }
    RingCopies copies;
    auto& ready = copies.ready;
    size_t len[2] = {0, 0}, sent = 0, done = 0;
    auto submit = [&](int i) {
        len[i] = std::min(PinnedRing::slot, n - sent);
        if (len[i]) ready[i] = q.memcpy(stage + i * PinnedRing::slot, src + sent, len[i] * sizeof(float));
        sent += len[i];
    };
    submit(0);
    submit(1);
    out.resize(n);
    for (int i = 0; len[i]; i ^= 1) {
        ready[i].wait_and_throw();
        std::memcpy(out.data() + done, stage + i * PinnedRing::slot, len[i] * sizeof(float));
        done += len[i];
        submit(i);
    }
}

// Wait before the host buffers declared above it go out of scope, including
// when an exception leaves copies in flight.
struct DrainOnExit {
    sycl::queue& q;
    ~DrainOnExit() { try { q.wait(); } catch (...) {} }
};
} // namespace detail

class MuseVisionEncoder {
public:
    struct Matrix { const uint8_t* data = nullptr; uint32_t type = 0; };
    struct Block {
        const float *ln1w,*ln1b,*ln2w,*ln2b,*qb,*kb,*vb,*ob,*upb,*downb;
        Matrix wq,wk,wv,wo,up,down;
    };

    MuseVisionEncoder(DeviceContext& device, const std::string& path)
        : dc(device), q(device.q), ring(device.ctx),
          pinned_d2h(env_flag("B70_MUSE_VIT_PINNED_D2H", false)),
          interleaved(env_flag("B70_MUSE_VIT_INTERLEAVED", true)) {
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
        // Quantized ViT projections go through gemm_packed. The mm.* layers use
        // gemm, which reads GGUF block order, so a Q8_0 mm.* must stay unpacked.
        auto matrix = [&](const std::string& name, bool pack = true) {
            const auto& t = gg.tensors.at(name);
            if (pack && (t.type == GGML_Q4_1 || t.type == GGML_Q8_0)) {
                // Reuse the upload buffer, with one device allocation per tensor.
                detail::pack_vnni_tile16(t.type, t.host_ptr, int(t.ne[1]), int(t.ne[0]), stage);
                if (stage.size() != t.nbytes) throw std::logic_error("Muse ViT packed size");
                auto* dst = dc.alloc_dev<uint8_t>(t.nbytes);
                q.memcpy(dst, stage.data(), t.nbytes).wait_and_throw();
                return Matrix{dst,t.type};
            }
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
        mm0=matrix("mm.0.weight",false); mm1=matrix("mm.1.weight",false); mm2=matrix("mm.2.weight",false);
        meta=dc.alloc_dev<int32_t>(metadata_ints(max_patches));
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

    int encode(const uint8_t* rgb, size_t rgb_len, int w, int h, std::vector<float>& out_host_rows,
               double* cpu_preproc_ms = nullptr, double* gpu_vit_ms = nullptr) {
        const auto t0=std::chrono::steady_clock::now();
        const Geometry geo=plan_geometry(w,h,max_tokens);
        if (!rgb || rgb_len!=geo.rgb_bytes) throw std::invalid_argument("Muse vision: RGB byte count mismatch");
        ensure_scratch(geo.patches);
        const GridPlan plan=build_grid_plan(geo.gw,geo.gh);
        auto resized=preprocess_rgb_stretch_lanczos({rgb,rgb_len},w,h,geo.rw,geo.rh,cfg);
        if (!interleaved) {
            std::vector<float> planar(resized.size());
            const size_t plane=size_t(geo.rw)*geo.rh;
            for (size_t i=0;i<plane;++i) for (int c=0;c<3;++c) planar[size_t(c)*plane+i]=resized[i*3+c];
            resized.swap(planar);
        }
        auto positions=interpolate_pos_embd(pos_table,geo.gw,geo.gh);
        const auto tables=build_index_tables(plan);
        if (tables.data.size()>metadata_ints(max_patches)) throw std::logic_error("Muse vision: index table size");
        const int32_t *sp=meta+tables.sp,*inv=meta+tables.inv,*pw=meta+tables.pos_w,*ph=meta+tables.pos_h,
                      *ds=meta+tables.ds,*so=meta+tables.offsets,*sl=meta+tables.lens,*sq=meta+tables.qbases,
                      *global_off=meta+tables.global_offset,*global_len=meta+tables.global_len,
                      *global_q=meta+tables.global_qbase;
        const int32_t global_groups=(plan.n_tok+63)/64;
        const bool xmx=detail::xmx_enabled(); // one mode for the whole picture
        const detail::DrainOnExit drain{q};
        const auto prepared = std::chrono::steady_clock::now();
        q.memcpy(d_rgb,resized.data(),resized.size()*4);
        q.memcpy(d_x,positions.data(),positions.size()*4);
        q.memcpy(meta,tables.data.data(),tables.data.size()*4);
        // The in-order queue already runs the kernels after the copies. Only a
        // timed caller needs the boundary between upload and ViT.
        if (gpu_vit_ms) q.wait_and_throw();
        const auto uploaded = std::chrono::steady_clock::now();
        q.parallel_for(detail::flat(size_t(plan.n_tok)*588),
                       detail::PatchifyKernel{{},d_rgb,d_pix,geo.rw,geo.gw,geo.gh,interleaved});
        detail::gemm(q,patch.type,patch.data,d_pix,d_x,nullptr,1536,588,plan.n_tok,true,false,xmx);
        layer_norm(d_x,pre_w,pre_b,d_xn,plan.n_tok);
        gather(d_xn,d_x,sp,plan.n_tok);
        for (int l=0;l<50;++l) {
            const Block& b=blocks[l];
            layer_norm(d_x,b.ln1w,b.ln1b,d_xn,plan.n_tok);
            detail::gemm_packed(q,b.wq.type,b.wq.data,d_xn,d_q,b.qb,1536,1536,plan.n_tok,false,false,xmx);
            detail::gemm_packed(q,b.wk.type,b.wk.data,d_xn,d_k,b.kb,1536,1536,plan.n_tok,false,false,xmx);
            detail::gemm_packed(q,b.wv.type,b.wv.data,d_xn,d_v,b.vb,1536,1536,plan.n_tok,false,false,xmx);
            detail::rope2d(q,d_q,pw,ph,plan.n_tok); detail::rope2d(q,d_k,pw,ph,plan.n_tok);
            if (is_global_layer(l))
                detail::attention(q,d_q,d_k,d_v,d_att,plan.n_tok,global_off,global_len,global_q,1,global_groups,xmx);
            else
                detail::attention(q,d_q,d_k,d_v,d_att,plan.n_tok,so,sl,sq,int(plan.sp_window_lens.size()),tables.query_groups,xmx);
            detail::gemm_packed(q,b.wo.type,b.wo.data,d_att,d_x,b.ob,1536,1536,plan.n_tok,true,false,xmx);
            layer_norm(d_x,b.ln2w,b.ln2b,d_xn,plan.n_tok);
            detail::gemm_packed(q,b.up.type,b.up.data,d_xn,d_ff,b.upb,8960,1536,plan.n_tok,false,true,xmx);
            detail::gemm_packed(q,b.down.type,b.down.data,d_ff,d_x,b.downb,1536,8960,plan.n_tok,true,false,xmx);
        }
        gather(d_x,d_xn,inv,plan.n_tok);
        layer_norm(d_xn,post_w,post_b,d_x,plan.n_tok);
        q.parallel_for(detail::flat(size_t(plan.n_tok)*1536),
                       detail::PixelShuffleKernel{{},d_x,d_q,ds,plan.n_tok});
        detail::gemm(q,mm0.type,mm0.data,d_q,d_ff,nullptr,4096,6144,plan.n_out,false,true,xmx);
        detail::gemm(q,mm1.type,mm1.data,d_ff,d_q,nullptr,4096,4096,plan.n_out,false,true,xmx);
        detail::gemm(q,mm2.type,mm2.data,d_q,d_out,nullptr,6656,4096,plan.n_out,false,false,xmx);
        if (cpu_preproc_ms) *cpu_preproc_ms = std::chrono::duration<double, std::milli>(prepared-t0).count();
        if (gpu_vit_ms) {
            // Timed tests only. Exclude host transfers from the ViT wall time.
            q.wait_and_throw();
            *gpu_vit_ms = std::chrono::duration<double, std::milli>(
                std::chrono::steady_clock::now()-uploaded).count();
        }
        detail::read_rows(q,d_out,size_t(plan.n_out)*6656,out_host_rows,pinned_d2h?&ring:nullptr);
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
    int32_t *meta;
    detail::PinnedRing ring;
    const bool pinned_d2h, interleaved; // read once, at load
    float *storage=nullptr,*d_pix,*d_x,*d_xn,*d_q,*d_k,*d_v,*d_att,*d_ff,*d_out,*d_rgb;
    std::array<std::array<std::array<uint8_t,32>,2>,2> identities{};

    void allocate_scratch(int patches) {
        storage=dc.alloc_dev<float>(scratch_floats(patches));
        scratch_bytes=scratch_floats(patches)*4; capacity=patches;
        float* p=storage;
        auto take=[&](int width) { float* r=p; p+=size_t(patches)*width; return r; };
        d_x=take(1536); d_xn=take(1536); d_q=take(1536); d_k=take(1536); d_v=take(1536); d_att=take(1536);
        d_ff=take(8960); d_out=take(1664);
        d_pix=d_ff; d_rgb=d_out;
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
