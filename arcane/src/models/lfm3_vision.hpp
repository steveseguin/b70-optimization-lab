// models/lfm3_vision.hpp — Wave-16P Track B: native LFM2-VL image encoder for Lfm3Graph (--vision <mmproj.gguf>).
//
// clip.projector_type "lfm2" / "lfm2v" (LiquidAI LFM2-VL-1.6B mmproj): SigLIP2 NaFlex ViT (26 blocks, 1152 wide,
// 16 heads x 72, GELU-tanh FFN 4304, LayerNorm 1e-6, learned 16x16 position grid resized to the picture's patch
// grid), post LayerNorm, 2x2 pixel unshuffle (llama.cpp build_patch_merge_permute), optional LayerNorm 1e-5
// (mm.input_norm), mm.1 (4608 -> 2560) + GELU-tanh, mm.2 (2560 -> text n_embd). References read: llama.cpp mtmd
// siglip.cpp (PROJECTOR_TYPE_LFM2), mtmd-graph.cpp (resize_position_embeddings, build_patch_merge_permute) and
// mtmd-image.cpp (mtmd_image_preprocessor_lfm2::smart_resize, Pillow fixed-point resize).
//
// Single tile only: smart_resize rounds H and W to multiples of patch_size * scale_factor (32 px), and bounds the
// output at B70_LFM2_VISION_MAX_TOKENS (default 1024 tokens = 4096 patches), so 512x512, 1024x1024 and 1920x1080
// encode in one ViT pass and register one contiguous picture-id range. (llama.cpp tiles above 256 tokens; this
// encoder deliberately keeps one tile so Arcane's `I` pipe returns one [first_id .. first_id + rows - 1] range.)
//
// GEMMs and attention run on Xe2 XMX DPAS (b70::vit_xe2::matmul / attention, FullAttention<72>) by default;
// B70_VIT_XMX=0 selects the scalar SIMT kernels below (sub-group 16, 128 GRF). Issue #417: a B70_XE_LPG build
// never includes xe2_vit_ops.hpp (no DPAS / ESIMD in its SPIR-V module) and always runs the SIMT kernels. All buffers are device USM on the
// text model's card; pictures are staged through ordinary pageable vectors (no host USM, no mlock, no madvise).
#pragma once

#include "device.hpp"
#include "gguf.hpp"
#include "kernel_plan_config.hpp"
#ifndef B70_XE_LPG
#include "kernels/dpas/xe2_vit_ops.hpp"
#endif
#include "kernels/dpas/xe2_vit_preproc.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace b70::lfm3_vision {

inline constexpr int SG = 16;
inline constexpr int max_tokens_limit = 4096;

// ---- SHA-256 (FIPS 180-4) for the picture content cache ---------------------------------------------------------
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
            if (fill_ == 64) {
                block(buf_);
                fill_ = 0;
            }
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
            0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
            0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
            0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
            0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
            0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
            0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
            0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
            0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = uint32_t(b[4 * i]) << 24 | uint32_t(b[4 * i + 1]) << 16 | uint32_t(b[4 * i + 2]) << 8 | b[4 * i + 3];
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = rotr(w[i - 15], 7) ^ rotr(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = rotr(w[i - 2], 17) ^ rotr(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h_[0], bb = h_[1], c = h_[2], d = h_[3], e = h_[4], f = h_[5], g = h_[6], h = h_[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = h + (rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25)) + ((e & f) ^ (~e & g)) + k[i] + w[i];
            const uint32_t t2 = (rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22)) + ((a & bb) ^ (a & c) ^ (bb & c));
            h = g; g = f; f = e; e = d + t1; d = c; c = bb; bb = a; a = t1 + t2;
        }
        h_[0] += a; h_[1] += bb; h_[2] += c; h_[3] += d; h_[4] += e; h_[5] += f; h_[6] += g; h_[7] += h;
    }
};

// ---- Geometry: Lfm2VlImageProcessor.smart_resize (single tile) --------------------------------------------------
struct Geometry {
    int rw = 0, rh = 0;        // resized picture in pixels (multiples of patch * merge)
    int gw = 0, gh = 0;        // patch grid
    int patches = 0, rows = 0; // ViT rows, projected picture rows (patches / merge^2)
    size_t rgb_bytes = 0;      // input w * h * 3
};

inline Geometry plan_geometry(int w, int h, int patch, int merge, int min_tokens, int max_tokens) {
    if (w < 1 || h < 1 || w > 16384 || h > 16384)
        throw std::invalid_argument("lfm2 vision: picture size must be 1..16384 pixels per side");
    const int align = patch * merge;
    const double height = h, width = w;
    const double max_px = double(max_tokens) * align * align, min_px = double(min_tokens) * align * align;
    // Python round() is half-to-even; std::nearbyint follows the default FE_TONEAREST mode.
    int h_bar = std::max(align, int(std::nearbyint(height / align)) * align);
    int w_bar = std::max(align, int(std::nearbyint(width / align)) * align);
    if (double(h_bar) * w_bar > max_px) {
        const double beta = std::sqrt(height * width / max_px);
        h_bar = std::max(align, int(std::floor(height / beta / align)) * align);
        w_bar = std::max(align, int(std::floor(width / beta / align)) * align);
    } else if (double(h_bar) * w_bar < min_px) {
        const double beta = std::sqrt(min_px / (height * width));
        h_bar = int(std::ceil(height * beta / align)) * align;
        w_bar = int(std::ceil(width * beta / align)) * align;
    }
    Geometry g;
    g.rw = w_bar;
    g.rh = h_bar;
    g.gw = w_bar / patch;
    g.gh = h_bar / patch;
    const int64_t patches = int64_t(g.gw) * g.gh;
    const int64_t rows = patches / (int64_t(merge) * merge);
    if (rows < 1 || rows > max_tokens)
        throw std::invalid_argument("lfm2 vision: picture aspect ratio exceeds B70_LFM2_VISION_MAX_TOKENS (" +
                                    std::to_string(rows) + " rows > " + std::to_string(max_tokens) + ")");
    g.patches = int(patches);
    g.rows = int(rows);
    g.rgb_bytes = size_t(w) * size_t(h) * 3;
    return g;
}

inline std::vector<uint8_t> read_rgb(const std::string& path, size_t bytes) {
    std::FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) throw std::invalid_argument("lfm2 vision: cannot open picture file " + path);
    std::vector<uint8_t> data(bytes);
    const size_t got = bytes ? std::fread(data.data(), 1, bytes, f) : 0;
    const int extra = std::fgetc(f);
    std::fclose(f);
    if (got != bytes || extra != EOF)
        throw std::invalid_argument("lfm2 vision: picture file must hold exactly width * height * 3 bytes");
    return data;
}

// Pillow ImagingResample (BILINEAR, 22-bit fixed point, uint8 between the horizontal and the vertical pass), the
// mtmd img_tool::resize_pillow path. A pass whose size is unchanged is the identity and is skipped.
inline std::vector<uint8_t> resize_bilinear_pillow(const uint8_t* src, int w, int h, int ow, int oh) {
    constexpr int bits = 22;
    struct Taps {
        std::vector<int> first, count;
        std::vector<int32_t> weights;
        int ksize = 0;
    };
    auto make = [](int in, int out) {
        Taps t;
        const double scale = double(in) / out;
        const double filterscale = std::max(1.0, scale);
        const double support = 1.0 * filterscale;
        t.ksize = int(std::ceil(support)) * 2 + 1;
        t.first.resize(size_t(out));
        t.count.resize(size_t(out));
        t.weights.assign(size_t(out) * t.ksize, 0);
        std::vector<double> k(size_t(t.ksize));
        for (int xx = 0; xx < out; ++xx) {
            const double center = (xx + 0.5) * scale, ss = 1.0 / filterscale;
            int xmin = int(center - support + 0.5);
            if (xmin < 0) xmin = 0;
            int xmax = int(center + support + 0.5);
            if (xmax > in) xmax = in;
            xmax -= xmin;
            double ww = 0.0;
            for (int x = 0; x < xmax; ++x) {
                double v = (x + xmin - center + 0.5) * ss;
                v = v < 0.0 ? -v : v;
                k[size_t(x)] = v < 1.0 ? 1.0 - v : 0.0;
                ww += k[size_t(x)];
            }
            for (int x = 0; x < xmax; ++x) {
                const double nv = ww != 0.0 ? k[size_t(x)] / ww : 0.0;
                const double r = nv * double(1 << bits) + (nv < 0 ? -0.5 : 0.5);
                t.weights[size_t(xx) * t.ksize + x] = int32_t(r);
            }
            t.first[size_t(xx)] = xmin;
            t.count[size_t(xx)] = xmax;
        }
        return t;
    };
    auto clip8 = [](int32_t v) { return uint8_t(v < 0 ? 0 : v > 255 ? 255 : v); };
    std::vector<uint8_t> cur(src, src + size_t(w) * h * 3);
    int cw = w;
    if (ow != w) {
        const Taps t = make(w, ow);
        std::vector<uint8_t> out(size_t(ow) * h * 3);
        for (int y = 0; y < h; ++y)
            for (int xx = 0; xx < ow; ++xx) {
                const int32_t* k = &t.weights[size_t(xx) * t.ksize];
                const uint8_t* p = cur.data() + (size_t(y) * cw + t.first[size_t(xx)]) * 3;
                int32_t s[3] = {1 << (bits - 1), 1 << (bits - 1), 1 << (bits - 1)};
                for (int x = 0; x < t.count[size_t(xx)]; ++x, p += 3)
                    for (int c = 0; c < 3; ++c) s[c] += p[c] * k[x];
                for (int c = 0; c < 3; ++c) out[(size_t(y) * ow + xx) * 3 + c] = clip8(s[c] >> bits);
            }
        cur.swap(out);
        cw = ow;
    }
    if (oh != h) {
        const Taps t = make(h, oh);
        std::vector<uint8_t> out(size_t(cw) * oh * 3);
        for (int yy = 0; yy < oh; ++yy) {
            const int32_t* k = &t.weights[size_t(yy) * t.ksize];
            for (int x = 0; x < cw; ++x) {
                int32_t s[3] = {1 << (bits - 1), 1 << (bits - 1), 1 << (bits - 1)};
                for (int y = 0; y < t.count[size_t(yy)]; ++y) {
                    const uint8_t* p = cur.data() + (size_t(t.first[size_t(yy)] + y) * cw + x) * 3;
                    for (int c = 0; c < 3; ++c) s[c] += p[c] * k[y];
                }
                for (int c = 0; c < 3; ++c) out[(size_t(yy) * cw + x) * 3 + c] = clip8(s[c] >> bits);
            }
        }
        cur.swap(out);
    }
    return cur;
}

inline std::vector<float> patchify_cpu(const uint8_t* resized, const Geometry& geo, int PS,
                                       const float* mean, const float* stdv) {
    const int KP = 3 * PS * PS;
    // Raster patch order (row py * gw + px), pixels [c][ky][kx], (v / 255 - mean) / std.
    std::vector<float> pix(size_t(geo.patches) * KP);
    for (int py = 0; py < geo.gh; ++py)
        for (int px = 0; px < geo.gw; ++px) {
            float* dst = pix.data() + (size_t(py) * geo.gw + px) * KP;
            for (int c = 0; c < 3; ++c)
                for (int ky = 0; ky < PS; ++ky)
                    for (int kx = 0; kx < PS; ++kx) {
                        const size_t yy = size_t(py) * PS + ky, xx = size_t(px) * PS + kx;
                        const float v = float(resized[(yy * size_t(geo.rw) + xx) * 3 + size_t(c)]);
                        dst[(c * PS + ky) * PS + kx] = (v / 255.0f - mean[c]) / stdv[c];
                    }
        }
    return pix;
}

// Antialiased bilinear (triangle filter, half-pixel centres, support widened when shrinking, renormalised at the
// borders): ggml_interpolate BILINEAR | ANTIALIAS = torch interpolate(bilinear, align_corners=False, antialias=True).
inline std::vector<std::pair<int, std::vector<double>>> triangle_taps(int in, int out) {
    std::vector<std::pair<int, std::vector<double>>> taps(static_cast<size_t>(out));
    const double scale = double(in) / out, fs = std::max(1.0, scale), support = fs;
    for (int i = 0; i < out; ++i) {
        const double center = (i + 0.5) * scale;
        const int lo = std::max(0, int(center - support + 0.5));
        const int hi = std::min(in, int(center + support + 0.5));
        std::vector<double> w;
        double total = 0.0;
        for (int j = lo; j < hi; ++j) {
            const double x = std::abs((j + 0.5 - center) / fs);
            const double v = x < 1.0 ? 1.0 - x : 0.0;
            w.push_back(v);
            total += v;
        }
        for (double& v : w) v = total > 0.0 ? v / total : 0.0;
        taps[size_t(i)] = {lo, std::move(w)};
    }
    return taps;
}

// ---- Device kernels (SIMT: 128 GRF, sub-group 16) -------------------------------------------------------------
namespace detail {

// 128 GRF and the required sub-group size of 16 (the properties form of [[sycl::reqd_sub_group_size(16)]]; icpx
// rejects a kernel carrying both the attribute and a properties list, so the repo convention is the property).
struct Props {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>,
            sycl::ext::oneapi::experimental::sub_group_size<SG>};
    }
};

// The position oracle accumulates in binary64 and rounds to float *after* the last tap.
// Reproduce its two rounding steps (multiply then add) with 32-bit integer registers.
// GGUF inputs are finite binary32, and the nonzero triangle weights are normal binary64.
// Products and sums therefore stay well inside the binary64 exponent range.
struct Words {
    uint32_t hi = 0, lo = 0;

    Words left(int n) const {
        if (!n) return *this;
        if (n >= 32) return {lo << (n - 32), 0};
        return {(hi << n) | (lo >> (32 - n)), lo << n};
    }
    // Shift right, folding all discarded bits into a sticky bit for nearest-even rounding.
    Words right_jam(int n) const {
        if (!n) return *this;
        if (n >= 64) return {0, uint32_t((hi | lo) != 0)};
        if (n == 32) return {0, hi | uint32_t(lo != 0)};
        if (n > 32) return {0, (hi >> (n - 32)) | uint32_t(((hi << (64 - n)) | lo) != 0)};
        return {hi >> n, (hi << (32 - n)) | (lo >> n) | uint32_t((lo << (32 - n)) != 0)};
    }
    Words plus(Words other) const {
        const uint32_t low = lo + other.lo;
        return {hi + other.hi + uint32_t(low < lo), low};
    }
    Words minus(Words other) const {
        return {hi - other.hi - uint32_t(lo < other.lo), lo - other.lo};
    }
};

// sig has its leading one at bit 52; a zero significand represents +0.
struct PositionSum {
    Words sig{};
    int exp = 0;
    uint32_t sign = 0;

    void round_up(bool increment) {
        if (increment) sig = sig.plus({0, 1});
        if (sig.hi == (1u << 21)) {
            sig = {1u << 20, 0};
            ++exp;
        }
    }

    static PositionSum product(uint32_t weight_lo, uint32_t weight_hi, float value) {
        const uint32_t bits = sycl::bit_cast<uint32_t>(value);
        uint32_t mant = bits & 0x7fffffu;
        int exp32 = int((bits >> 23) & 0xffu) - 127;
        if (exp32 == -127) {
            if (!mant) return {};
            const int left = int(sycl::clz(mant)) - 8;
            mant <<= left;
            exp32 = -126 - left;
        } else {
            mant |= 1u << 23;
        }
        const uint32_t upper = (weight_hi & 0xfffffu) | (1u << 20);
        const uint32_t low = weight_lo * mant, carry = sycl::mul_hi(weight_lo, mant);
        const uint32_t mid = upper * mant + carry;
        const uint32_t high = sycl::mul_hi(upper, mant) + uint32_t(mid < carry);
        const int shift = 23 + int(high >= (1u << 12));
        const uint32_t halfway = 1u << (shift - 1);
        const uint32_t rem = low & (2 * halfway - 1);
        PositionSum result{{(high << (32 - shift)) | (mid >> shift),
                            (mid << (32 - shift)) | (low >> shift)},
                           int(weight_hi >> 20) - 1023 + exp32 + shift - 23, bits & 0x80000000u};
        result.round_up(rem > halfway || (rem == halfway && (result.sig.lo & 1u)));
        return result;
    }

    void add(PositionSum term) {
        if (!term.sig.hi) return;
        if (!sig.hi) {
            *this = term;
            return;
        }
        if (exp < term.exp || (exp == term.exp && (sig.hi < term.sig.hi ||
            (sig.hi == term.sig.hi && sig.lo < term.sig.lo)))) {
            const PositionSum smaller = *this;
            *this = term;
            term = smaller;
        }
        Words a = sig.left(3);
        const Words b = term.sig.left(3).right_jam(exp - term.exp);
        a = sign == term.sign ? a.plus(b) : a.minus(b);
        if (!(a.hi | a.lo)) {
            *this = {};
            return;
        }
        // The normalized leading one belongs at bit 55, above the three rounding bits.
        const int left = a.hi ? int(sycl::clz(a.hi)) - 8 : int(sycl::clz(a.lo)) + 24;
        a = left < 0 ? a.right_jam(1) : a.left(left);
        exp -= left;
        const uint32_t rem = a.lo & 7u;
        sig = {a.hi >> 3, (a.hi << 29) | (a.lo >> 3)};
        round_up(rem > 4 || (rem == 4 && (sig.lo & 1u)));
    }

    float to_float() const {
        if (!sig.hi) return 0.0f;
        // Move the binary32 mantissa to bit 3, retaining guard/round/sticky for subnormals as well.
        const uint32_t extended = sig.right_jam(26 + sycl::max(-126 - exp, 0)).lo;
        uint32_t mant = extended >> 3;
        const uint32_t rem = extended & 7u;
        mant += uint32_t(rem > 4 || (rem == 4 && (mant & 1u)));
        const uint32_t bias = uint32_t(sycl::max(exp + 126, 0)) << 23;
        return sycl::bit_cast<float>(sign | (bias + mant));
    }
};

struct BuildLfmPosKernel : Props {
    const float* table;
    const uint32_t* coeff;
    float* out;
    int width;
    void operator()(sycl::nd_item<2> it) const {
        const int patch = int(it.get_global_id(0)), ch = int(it.get_global_id(1));
        if (ch >= width) return;
        PositionSum sum;
        for (uint32_t k = coeff[patch]; k < coeff[patch + 1]; k += 3) {
            const float value = table[size_t(coeff[k]) * width + ch];
            sum.add(PositionSum::product(coeff[k + 1], coeff[k + 2], value));
        }
        out[size_t(patch) * width + ch] = sum.to_float();
    }
};

// One sub-group per row: y = (x - mean) / sqrt(var + eps) * w + b. w / b may be null (identity / zero).
struct LayerNorm : Props {
    const float* x;
    const float *w, *b;
    float* y;
    int rows, width;
    float eps;
    void operator()(sycl::nd_item<1> it) const {
        const auto sg = it.get_sub_group();
        const int row = int(it.get_global_id(0) / SG);
        if (row >= rows) return;
        const int lane = int(sg.get_local_linear_id());
        const float* src = x + size_t(row) * width;
        float s = 0.f;
        for (int i = lane; i < width; i += SG) s += src[i];
        const float mean = sycl::reduce_over_group(sg, s, sycl::plus<float>()) / float(width);
        float v = 0.f;
        for (int i = lane; i < width; i += SG) {
            const float d = src[i] - mean;
            v += d * d;
        }
        const float inv = sycl::rsqrt(sycl::reduce_over_group(sg, v, sycl::plus<float>()) / float(width) + eps);
        float* dst = y + size_t(row) * width;
        for (int i = lane; i < width; i += SG) {
            float o = (src[i] - mean) * inv;
            if (w) o *= w[i];
            if (b) o += b[i];
            dst[i] = o;
        }
    }
};

template<class WT>
inline float load_w(const WT* w, size_t i) {
    return float(w[i]);
}

// Scalar fallback GEMM: y[m][r] (+)= act(sum_k W[r][k] x[m][k] + bias[r]). One item per output, sub-group 16.
template<class WT>
struct Gemm : Props {
    const WT* w;
    const float* x;
    float* y;
    const float* bias;
    int rows, cols, n;
    bool add_to_y;
    int act;   // 0 none, 1 gelu_tanh
    void operator()(sycl::nd_item<1> it) const {
        const size_t id = it.get_global_id(0);
        if (id >= size_t(rows) * n) return;
        const int r = int(id % size_t(rows)), m = int(id / size_t(rows));
        const WT* wr = w + size_t(r) * cols;
        const float* xr = x + size_t(m) * cols;
        float acc = 0.f;
        for (int k = 0; k < cols; ++k) acc += load_w(wr, size_t(k)) * xr[k];
        if (bias) acc += bias[r];
        if (act == 1) acc = 0.5f * acc * (1.f + sycl::tanh(0.7978845608028654f * (acc + 0.044715f * acc * acc * acc)));
        float* dst = y + size_t(m) * rows + r;
        *dst = add_to_y ? *dst + acc : acc;
    }
};

// Scalar fallback attention: one item per (query, head), online softmax over all keys (bidirectional ViT).
struct Attention : Props {
    static constexpr int MAXHD = 128;
    const float *q, *k, *v;
    float* out;
    int n, heads, hd, stride;
    float scale;
    void operator()(sycl::nd_item<1> it) const {
        const size_t id = it.get_global_id(0);
        if (id >= size_t(n) * heads) return;
        const int head = int(id % size_t(heads)), qi = int(id / size_t(heads));
        const float* qr = q + size_t(qi) * stride + size_t(head) * hd;
        float acc[MAXHD];
        for (int d = 0; d < hd; ++d) acc[d] = 0.f;
        float mx = -std::numeric_limits<float>::infinity(), sum = 0.f;
        for (int j = 0; j < n; ++j) {
            const float* kr = k + size_t(j) * stride + size_t(head) * hd;
            float s = 0.f;
            for (int d = 0; d < hd; ++d) s += qr[d] * kr[d];
            s *= scale;
            const float nm = sycl::fmax(mx, s);
            const float alpha = sycl::exp(mx - nm), p = sycl::exp(s - nm);
            const float* vr = v + size_t(j) * stride + size_t(head) * hd;
            for (int d = 0; d < hd; ++d) acc[d] = acc[d] * alpha + p * vr[d];
            sum = sum * alpha + p;
            mx = nm;
        }
        float* o = out + (size_t(qi) * heads + head) * hd;
        const float inv = 1.f / sum;
        for (int d = 0; d < hd; ++d) o[d] = acc[d] * inv;
    }
};

// build_patch_merge_permute(scale_factor = s): token t = (y / s) * (gw / s) + x / s, feature (y % s) * s * C +
// (x % s) * C + c, where patch (x, y) is row y * gw + x of the ViT output.
struct Unshuffle : Props {
    const float* x;
    float* y;
    int gw, gh, s, C;
    void operator()(sycl::nd_item<1> it) const {
        const size_t id = it.get_global_id(0);
        const size_t total = size_t(gw) * gh * C;
        if (id >= total) return;
        const int c = int(id % size_t(C));
        const size_t p = id / size_t(C);
        const int px = int(p % size_t(gw)), py = int(p / size_t(gw));
        const int t = (py / s) * (gw / s) + px / s;
        const int f = ((py % s) * s + (px % s)) * C + c;
        y[size_t(t) * size_t(s * s * C) + size_t(f)] = x[id];
    }
};

inline sycl::nd_range<1> flat(size_t count, size_t wg = 128) {
    return sycl::nd_range<1>((count + wg - 1) / wg * wg, wg);
}

} // namespace detail

// ---- Encoder ---------------------------------------------------------------------------------------------------
class Encoder {
public:
    struct Matrix {
        const void* data = nullptr;
        uint32_t type = 0;
    };
    struct Blk {
        const float *ln1w, *ln1b, *qb, *kb, *vb, *ob, *ln2w, *ln2b, *upb, *downb;
        Matrix wq, wk, wv, wo, up, down;
    };

    // Loads and validates the mmproj on dc's card (dc.alloc_dev: freed with the card context). target_embd is the
    // text model's n_embd and must equal clip.vision.projection_dim (the mm.2 output width).
    Encoder(const std::string& path, DeviceContext& dc, int target_embd) : dc(dc), q(dc.q) {
        if (!q.is_in_order()) throw std::invalid_argument("lfm2 vision: queue must be in-order");
        GGUFFile g(path, GGUFFile::SingleFileOnly{});
        auto pt = g.meta_s.find("clip.projector_type");
        if (pt == g.meta_s.end()) pt = g.meta_s.find("clip.vision.projector_type");
        if (pt == g.meta_s.end() || (pt->second != "lfm2" && pt->second != "lfm2v"))
            throw std::invalid_argument(
                "lfm2 vision: " + path + " is not an LFM2-VL image encoder (clip.projector_type is " +
                (pt == g.meta_s.end() ? std::string("missing: not an mmproj GGUF")
                                      : "'" + pt->second + "'") +
                ", expected 'lfm2' or 'lfm2v'); pass the mmproj GGUF published with the LFM2-VL model");
        if (const auto it = g.meta_i.find("clip.has_vision_encoder"); it != g.meta_i.end() && it->second != 1)
            throw std::runtime_error("lfm2 vision: " + path + " has no vision encoder");
        if (const auto it = g.meta_i.find("clip.use_gelu"); it != g.meta_i.end() && it->second != 1)
            throw std::runtime_error("lfm2 vision: only clip.use_gelu = true (GELU-tanh) is implemented");
        auto dim = [&](const char* key, int64_t fallback) {
            const auto it = g.meta_i.find(key);
            const int64_t v = it == g.meta_i.end() ? fallback : it->second;
            if (v < 1 || v > (1 << 20)) throw std::runtime_error(std::string("lfm2 vision: invalid ") + key);
            return int(v);
        };
        C = dim("clip.vision.embedding_length", 1152);
        NH = dim("clip.vision.attention.head_count", 16);
        FF = dim("clip.vision.feed_forward_length", 4304);
        NL = dim("clip.vision.block_count", 26);
        PS = dim("clip.vision.patch_size", 16);
        MERGE = dim("clip.vision.projector.scale_factor", 2);
        if (C % NH) throw std::runtime_error("lfm2 vision: embedding_length is not a multiple of head_count");
        HD = C / NH;
        if (HD > detail::Attention::MAXHD) throw std::runtime_error("lfm2 vision: head dimension too large");
        if (PS < 8 || PS > 64) throw std::runtime_error("lfm2 vision: patch_size must be 8..64");
        if (MERGE < 2 || MERGE > 4) throw std::runtime_error("lfm2 vision: projector.scale_factor must be 2..4");
        KP = 3 * PS * PS;
        MC = C * MERGE * MERGE;
        if (const auto it = g.meta_f.find("clip.vision.attention.layer_norm_epsilon"); it != g.meta_f.end())
            eps = float(it->second);
        proj = dim("clip.vision.projection_dim", target_embd);
        if (proj != target_embd)
            throw std::runtime_error("lfm2 vision: projection_dim " + std::to_string(proj) +
                                     " does not match the text model's n_embd " + std::to_string(target_embd));
        // (rgb / 255 - mean) / std. GGUFFile keeps no float arrays; LFM2-VL's SigLIP2 mmproj stores
        // clip.vision.image_mean = image_std = [0.5, 0.5, 0.5] (checked on mmproj-LFM2-VL-1.6B-F16.gguf).
        for (int c = 0; c < 3; ++c) {
            mean[c] = 0.5f;
            stdv[c] = 0.5f;
        }
        max_tokens = env_tokens("B70_LFM2_VISION_MAX_TOKENS", 1024);
        min_tokens = std::min(max_tokens, env_tokens("B70_LFM2_VISION_MIN_TOKENS", 64));

        std::vector<uint8_t> stage(size_t(8) << 20);
        auto check = [&](const std::string& name, std::initializer_list<uint32_t> types,
                         std::initializer_list<uint64_t> shape) -> const TensorInfo& {
            const TensorInfo* t = g.find(name);
            if (!t) throw std::runtime_error("lfm2 vision: missing " + name);
            if (std::find(types.begin(), types.end(), t->type) == types.end())
                throw std::runtime_error("lfm2 vision: " + name + " has an unsupported type " + std::to_string(t->type) +
                                         " (the encoder reads F32 / F16 / BF16 mmproj tensors only)");
            if (t->n_dims != shape.size()) throw std::runtime_error("lfm2 vision: " + name + " has an unexpected rank");
            size_t i = 0, count = 1;
            for (uint64_t ne : shape) {
                if (t->ne[i++] != ne) throw std::runtime_error("lfm2 vision: " + name + " has an unexpected shape");
                count *= size_t(ne);
            }
            if (!t->host_ptr || t->nbytes != count * ggml_block_bytes(t->type))
                throw std::runtime_error("lfm2 vision: " + name + " has an unexpected size");
            return *t;
        };
        auto put = [&](const void* src, size_t bytes) -> void* {
            auto* dst = dc.alloc_dev<uint8_t>(bytes);
            for (size_t off = 0; off < bytes; off += stage.size()) {
                const size_t nb = std::min(stage.size(), bytes - off);
                std::memcpy(stage.data(), static_cast<const uint8_t*>(src) + off, nb);
                q.memcpy(dst + off, stage.data(), nb).wait_and_throw();
            }
            dev_bytes += bytes;
            return dst;
        };
        auto vec_f32 = [&](const TensorInfo& t, size_t n) {
            std::vector<float> v(n);
            dequant_row(t.type, t.host_ptr, v.data(), int(n));
            return static_cast<const float*>(put(v.data(), n * sizeof(float)));
        };
        auto vec = [&](const std::string& name, uint64_t n) {
            return vec_f32(check(name, {GGML_F32, GGML_F16, GGML_BF16}, {n}), size_t(n));
        };
        auto mat = [&](const std::string& name, uint64_t cols, uint64_t rows) {
            const auto& t = check(name, {GGML_F32, GGML_F16, GGML_BF16}, {cols, rows});
            return Matrix{put(t.host_ptr, t.nbytes), t.type};
        };
        // Patch conv: ggml (16, 16, 3, C) = row-major [C][3][16][16] = a [C][KP] matrix over [c][ky][kx] pixels.
        {
            const auto& t = check("v.patch_embd.weight", {GGML_F32, GGML_F16, GGML_BF16},
                                  {uint64_t(PS), uint64_t(PS), 3, uint64_t(C)});
            patch_w = Matrix{put(t.host_ptr, t.nbytes), t.type};
        }
        patch_b = vec("v.patch_embd.bias", C);
        {
            const TensorInfo* t = g.find("v.position_embd.weight");
            if (!t || t->n_dims != 2 || t->ne[0] != uint64_t(C))
                throw std::runtime_error("lfm2 vision: missing or malformed v.position_embd.weight");
            const int64_t npos = int64_t(t->ne[1]);
            GRID = int(std::lround(std::sqrt(double(npos))));
            if (int64_t(GRID) * GRID != npos) throw std::runtime_error("lfm2 vision: position grid is not square");
            check("v.position_embd.weight", {GGML_F32, GGML_F16, GGML_BF16}, {uint64_t(C), uint64_t(npos)});
            pos_host.resize(size_t(npos) * C);
            dequant_row(t->type, t->host_ptr, pos_host.data(), int(pos_host.size()));
            if (gpu_preproc) {
                d_pos_table = static_cast<const float*>(put(pos_host.data(), pos_host.size() * sizeof(float)));
                finite_pos = std::all_of(pos_host.begin(), pos_host.end(), [](float v) { return std::isfinite(v); });
            }
        }
        if (g.find("v.pre_ln.weight")) throw std::runtime_error("lfm2 vision: pre_ln is not implemented");
        if (g.find("v.post_ln.weight")) {
            post_w = vec("v.post_ln.weight", C);
            post_b = vec("v.post_ln.bias", C);
        }
        if (g.find("mm.input_norm.weight")) in_w = vec("mm.input_norm.weight", MC);
        if (g.find("mm.input_norm.bias")) {
            if (!in_w) throw std::runtime_error("lfm2 vision: mm.input_norm.bias without mm.input_norm.weight");
            in_b = vec("mm.input_norm.bias", MC);
        }
        {
            const TensorInfo* t = g.find("mm.1.weight");
            if (!t || t->n_dims != 2) throw std::runtime_error("lfm2 vision: missing mm.1.weight");
            PH = int(t->ne[1]);
        }
        mm1 = mat("mm.1.weight", MC, PH);
        mm1b = vec("mm.1.bias", PH);
        mm2 = mat("mm.2.weight", PH, proj);
        mm2b = vec("mm.2.bias", proj);
        blocks.resize(size_t(NL));
        for (int l = 0; l < NL; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            Blk& b = blocks[size_t(l)];
            b.ln1w = vec(p + "ln1.weight", C);
            b.ln1b = vec(p + "ln1.bias", C);
            b.wq = mat(p + "attn_q.weight", C, C);
            b.qb = vec(p + "attn_q.bias", C);
            b.wk = mat(p + "attn_k.weight", C, C);
            b.kb = vec(p + "attn_k.bias", C);
            b.wv = mat(p + "attn_v.weight", C, C);
            b.vb = vec(p + "attn_v.bias", C);
            b.wo = mat(p + "attn_out.weight", C, C);
            b.ob = vec(p + "attn_out.bias", C);
            b.ln2w = vec(p + "ln2.weight", C);
            b.ln2b = vec(p + "ln2.bias", C);
            b.up = mat(p + "ffn_up.weight", C, FF);
            b.upb = vec(p + "ffn_up.bias", FF);
            b.down = mat(p + "ffn_down.weight", FF, C);
            b.downb = vec(p + "ffn_down.bias", C);
        }
        // Activations for the largest picture allowed.
        const size_t np = size_t(max_tokens) * MERGE * MERGE;
        auto buf = [&](size_t count) {
            dev_bytes += count * sizeof(float);
            return dc.alloc_dev<float>(count);
        };
        d_pix = buf(np * KP);
        d_pos = buf(np * C);
        d_x = buf(np * C);
        d_xn = buf(np * C);
        d_q = buf(np * C);
        d_k = buf(np * C);
        d_v = buf(np * C);
        d_att = buf(np * C);
        const size_t ff_count = np * size_t(std::max({FF, C, PH}));
        ff_bytes = ff_count * sizeof(float);
        d_ff = buf(ff_count);
        d_out = buf(size_t(max_tokens) * size_t(proj));
        q.wait_and_throw();
        // Projector identity: SHA-256 over the file's size and its metadata-defining tensor bytes sample.
        Sha256 sh;
        sh.update(&g.file.size, sizeof(g.file.size));
        sh.update(pos_host.data(), std::min<size_t>(pos_host.size() * sizeof(float), 1u << 16));
        identity = sh.digest();
#ifdef B70_XE_LPG
        identity_fast = identity;   // SIMT FP32 GEMMs only: there is no 1-pass precision to keep apart
#else
        identity_fast = ::b70::vit_fast_fp16_identity(identity);
#endif
    }

    int max_picture_rows() const { return max_tokens; }
    int projection_dim() const { return proj; }
    size_t device_bytes() const { return dev_bytes + d_rgb_extra.capacity_bytes() + taps.capacity_bytes(); }
    double last_seconds() const { return last_s; }
    // Wave-16U: tagged while the XMX GEMMs run 1-pass (balanced / speed), so a mode switch never reuses rows.
    const std::array<uint8_t, 32>& projector_identity() const {
#ifdef B70_XE_LPG
        return identity;
#else
        return (use_xmx && ::b70::vit_fast_fp16_enabled()) ? identity_fast : identity;
#endif
    }
    Geometry geometry(int w, int h) const { return plan_geometry(w, h, PS, MERGE, min_tokens, max_tokens); }

    // Encode an RGB8 picture (w x h, rows top first) into [rows][proj] at device_out (this queue's context).
    int encode(const uint8_t* rgb, size_t rgb_len, int w, int h, float* device_out) {
        vit_preproc::DrainOnThrow drain(q, taps);
        const auto t0 = std::chrono::steady_clock::now();
        const Geometry geo = geometry(w, h);
        if (!rgb || rgb_len != geo.rgb_bytes) throw std::invalid_argument("lfm2 vision: RGB data of the wrong size");
        if (!device_out) throw std::invalid_argument("lfm2 vision: no output rows");
        const int n = geo.patches;
        if (gpu_preproc) {
            const bool cold = geo.gh != cached_gh_ || geo.gw != cached_gw_;
            if (cold) cached_gw_ = cached_gh_ = 0;
            const bool identity_grid = geo.gh == GRID && geo.gw == GRID;
            size_t coeff_bytes = 0;
            if (cold && finite_pos && !identity_grid) {
                pack_position_taps(geo);
                coeff_bytes = pos_coeff.size() * sizeof(uint32_t);
            }
            const size_t tmp_bytes = w != geo.rw ? size_t(h) * geo.rw * 3 : 0;
            const size_t needed = std::max(coeff_bytes, rgb_len + tmp_bytes);
            // In queue order the cold geometry and raw picture can both borrow the same dead FFN allocation.
            uint8_t* scratch = needed <= ff_bytes ? reinterpret_cast<uint8_t*>(d_ff) : d_rgb_extra.reserve(dc, needed);
            if (cold) {
                if (identity_grid) {
                    q.memcpy(d_pos, d_pos_table, size_t(n) * C * sizeof(float));
                } else if (finite_pos) {
                    auto* coeff = reinterpret_cast<uint32_t*>(scratch);
                    q.memcpy(coeff, pos_coeff.data(), coeff_bytes);
                    constexpr size_t wg = 128;
                    const size_t channels = (size_t(C) + wg - 1) / wg * wg;
                    q.parallel_for(sycl::nd_range<2>({size_t(n), channels}, {1, wg}),
                                   detail::BuildLfmPosKernel{{}, d_pos_table, coeff, d_pos, C});
                } else {
                    // Preserve host NaN propagation and payloads for non-finite GGUF position tables.
                    upload_positions(geo);
                }
            }
            taps.prepare(dc, q, w, h, geo.rw, geo.rh, vit_preproc::Filter::Bilinear);
            vit_preproc::PatchSpec spec{PS, 1, KP, 0};
            for (int c = 0; c < 3; ++c) {
                spec.mean[c] = mean[c];
                spec.stdv[c] = stdv[c];
            }
            q.memcpy(scratch, rgb, rgb_len);
            vit_preproc::patchify(q, scratch, tmp_bytes ? scratch + rgb_len : nullptr, d_pix,
                                  w, h, geo.rw, geo.rh, spec, taps);
        } else {
            const auto plane = resize_bilinear_pillow(rgb, w, h, geo.rw, geo.rh);
            const auto pix = patchify_cpu(plane.data(), geo, PS, mean, stdv);
            if (geo.gw != cached_gw_ || geo.gh != cached_gh_) upload_positions(geo);
            q.memcpy(d_pix, pix.data(), pix.size() * sizeof(float)).wait_and_throw();
        }
        q.memcpy(d_x, d_pos, size_t(n) * C * sizeof(float));
        // x = pos + patch conv + bias.
        matmul(patch_w, d_pix, d_x, patch_b, C, KP, n, true, false);
        const float scale = 1.0f / std::sqrt(float(HD));
        for (const Blk& b : blocks) {
            layer_norm(d_x, b.ln1w, b.ln1b, d_xn, n, C, eps);
            matmul(b.wq, d_xn, d_q, b.qb, C, C, n, false, false);
            matmul(b.wk, d_xn, d_k, b.kb, C, C, n, false, false);
            matmul(b.wv, d_xn, d_v, b.vb, C, C, n, false, false);
#ifndef B70_XE_LPG
            if (use_xmx && (HD == 64 || HD == 72)) {
                vit_xe2::attention(q, d_q, d_k, d_v, d_att, n, NH, HD, C, scale, d_ff, ff_bytes);
            } else
#endif
            {
                q.parallel_for(detail::flat(size_t(n) * NH, 64),
                               detail::Attention{{}, d_q, d_k, d_v, d_att, n, NH, HD, C, scale});
            }
            matmul(b.wo, d_att, d_x, b.ob, C, C, n, true, false);
            layer_norm(d_x, b.ln2w, b.ln2b, d_xn, n, C, eps);
            matmul(b.up, d_xn, d_ff, b.upb, FF, C, n, false, true);
            matmul(b.down, d_ff, d_x, b.downb, C, FF, n, true, false);
        }
        const float* vit = d_x;
        if (post_w) {
            layer_norm(d_x, post_w, post_b, d_xn, n, C, eps);
            vit = d_xn;
        }
        // Pixel unshuffle into d_q ([rows][MC] = n x C floats), optional input LayerNorm (1e-5), then the MLP.
        q.parallel_for(detail::flat(size_t(n) * C), detail::Unshuffle{{}, vit, d_q, geo.gw, geo.gh, MERGE, C});
        const float* merged = d_q;
        if (in_w || in_b) {
            layer_norm(d_q, in_w, in_b, d_k, geo.rows, MC, 1e-5f);
            merged = d_k;
        }
        matmul(mm1, merged, d_ff, mm1b, PH, MC, geo.rows, false, true);
        matmul(mm2, d_ff, device_out, mm2b, proj, PH, geo.rows, false, false);
        q.wait_and_throw();
        cached_gw_ = geo.gw;
        cached_gh_ = geo.gh;
        last_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return geo.rows;
    }

private:
    DeviceContext& dc;
    sycl::queue& q;
    const bool gpu_preproc = kernel_plan::vit_gpu_preproc_enabled();
    vit_preproc::TapCache taps;
    vit_preproc::DeviceBytes d_rgb_extra;
    size_t ff_bytes = 0;
    const float* d_pos_table = nullptr;
    bool finite_pos = true;
    std::vector<uint32_t> pos_coeff; // persistent pageable source for the asynchronous cold-geometry copy
    int C = 0, NH = 0, HD = 0, FF = 0, NL = 0, PS = 0, MERGE = 0, KP = 0, MC = 0, PH = 0, GRID = 0, proj = 0;
    int max_tokens = 0, min_tokens = 1, cached_gw_ = 0, cached_gh_ = 0;
    float eps = 1e-6f, mean[3] = {}, stdv[3] = {};
#ifdef B70_XE_LPG
    [[maybe_unused]] const bool use_xmx = false;   // Issue #417: no XMX on Xe-LPG; SIMT Gemm / Attention run
#else
    const bool use_xmx = kernel_plan::vit_xmx_enabled();
#endif
    size_t dev_bytes = 0;
    double last_s = 0.0;
    std::array<uint8_t, 32> identity{}, identity_fast{};   // identity_fast: 1-pass ViT GEMM (Wave-16U)
    Matrix patch_w{}, mm1{}, mm2{};
    const float *patch_b = nullptr, *post_w = nullptr, *post_b = nullptr, *in_w = nullptr, *in_b = nullptr;
    const float *mm1b = nullptr, *mm2b = nullptr;
    std::vector<float> pos_host;   // [GRID * GRID][C], ordinary pageable RAM
    std::vector<Blk> blocks;
    float *d_pix = nullptr, *d_pos = nullptr, *d_x = nullptr, *d_xn = nullptr, *d_q = nullptr, *d_k = nullptr;
    float *d_v = nullptr, *d_att = nullptr, *d_ff = nullptr, *d_out = nullptr;

    void layer_norm(const float* x, const float* w, const float* b, float* y, int rows, int width, float e) {
        q.parallel_for(sycl::nd_range<1>(size_t(rows) * SG, SG), detail::LayerNorm{{}, x, w, b, y, rows, width, e});
    }

    template<class WT>
    void matmul_t(const WT* w, const float* x, float* y, const float* bias, int rows, int cols, int n, bool add,
                  bool gelu) {
#ifndef B70_XE_LPG
        const bool aligned = rows % 16 == 0 && cols % 16 == 0 && size_t(cols) * sizeof(WT) >= 64 &&
                             ((reinterpret_cast<uintptr_t>(w) | reinterpret_cast<uintptr_t>(x)) & 63u) == 0 &&
                             ((reinterpret_cast<uintptr_t>(y) | reinterpret_cast<uintptr_t>(bias)) & 15u) == 0;
        if (use_xmx && aligned && !(add && gelu)) {
            vit_xe2::matmul<WT>(q, w, x, y, bias, nullptr, rows, cols, n, add,
                                gelu ? vit_xe2::Activation::gelu_tanh : vit_xe2::Activation::none,
                                ::b70::vit_fast_fp16_enabled());
            return;
        }
#endif
        q.parallel_for(detail::flat(size_t(rows) * n),
                       detail::Gemm<WT>{{}, w, x, y, bias, rows, cols, n, add, gelu ? 1 : 0});
    }

    void matmul(const Matrix& m, const float* x, float* y, const float* bias, int rows, int cols, int n, bool add,
                bool gelu) {
        switch (m.type) {
            case GGML_F16:
                matmul_t(static_cast<const sycl::half*>(m.data), x, y, bias, rows, cols, n, add, gelu);
                break;
            case GGML_BF16:
                matmul_t(static_cast<const sycl::ext::oneapi::bfloat16*>(m.data), x, y, bias, rows, cols, n, add, gelu);
                break;
            case GGML_F32:
                matmul_t(static_cast<const float*>(m.data), x, y, bias, rows, cols, n, add, gelu);
                break;
            default: throw std::logic_error("lfm2 vision: unsupported matrix type");
        }
    }

    // Word offsets per output patch followed by (base patch, low word, high word) triples.
    // Multiplying the two small host-side axis weights here preserves the CPU binary64 rounding.
    void pack_position_taps(const Geometry& geo) {
        const auto tx = triangle_taps(GRID, geo.gw), ty = triangle_taps(GRID, geo.gh);
        pos_coeff.resize(size_t(geo.patches) + 1);
        for (int y = 0; y < geo.gh; ++y) {
            const auto& [y0, wy] = ty[size_t(y)];
            for (int x = 0; x < geo.gw; ++x) {
                const auto& [x0, wx] = tx[size_t(x)];
                pos_coeff[size_t(y) * geo.gw + x] = uint32_t(pos_coeff.size());
                for (size_t j = 0; j < wy.size(); ++j)
                    for (size_t i = 0; i < wx.size(); ++i) {
                        const double weight = wy[j] * wx[i];
                        if (weight == 0.0) continue;
                        const uint64_t bits = std::bit_cast<uint64_t>(weight);
                        pos_coeff.push_back(uint32_t((size_t(y0) + j) * GRID + size_t(x0) + i));
                        pos_coeff.push_back(uint32_t(bits));
                        pos_coeff.push_back(uint32_t(bits >> 32));
                    }
            }
        }
        pos_coeff[size_t(geo.patches)] = uint32_t(pos_coeff.size());
    }

    // resize_position_embeddings: the GRID x GRID table (row y * GRID + x) resampled to (gh, gw), raster order.
    void upload_positions(const Geometry& geo) {
        cached_gw_ = cached_gh_ = 0;
        std::vector<float> out(size_t(geo.patches) * C);
        if (geo.gw == GRID && geo.gh == GRID) {
            out = pos_host;
        } else {
            const auto tx = triangle_taps(GRID, geo.gw), ty = triangle_taps(GRID, geo.gh);
            std::vector<double> acc(static_cast<size_t>(C));
            for (int y = 0; y < geo.gh; ++y)
                for (int x = 0; x < geo.gw; ++x) {
                    std::fill(acc.begin(), acc.end(), 0.0);
                    const auto& [y0, wy] = ty[size_t(y)];
                    const auto& [x0, wx] = tx[size_t(x)];
                    for (size_t j = 0; j < wy.size(); ++j)
                        for (size_t i = 0; i < wx.size(); ++i) {
                            const double wt = wy[j] * wx[i];
                            if (wt == 0.0) continue;
                            const float* src = pos_host.data() + (size_t(y0 + int(j)) * GRID + size_t(x0 + int(i))) * C;
                            for (int c = 0; c < C; ++c) acc[size_t(c)] += wt * src[c];
                        }
                    float* dst = out.data() + (size_t(y) * geo.gw + x) * C;
                    for (int c = 0; c < C; ++c) dst[c] = float(acc[size_t(c)]);
                }
        }
        q.memcpy(d_pos, out.data(), out.size() * sizeof(float)).wait_and_throw();
        cached_gw_ = geo.gw;
        cached_gh_ = geo.gh;
    }

    static int env_tokens(const char* name, int def) {
        const char* s = std::getenv(name);
        if (!s || !*s) return def;
        char* end = nullptr;
        const long v = std::strtol(s, &end, 10);
        if (!end || *end != '\0' || v < 1 || v > max_tokens_limit)
            throw std::invalid_argument(std::string(name) + " must be 1.." + std::to_string(max_tokens_limit));
        return int(v);
    }
};

} // namespace b70::lfm3_vision
