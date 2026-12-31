#pragma once
// models/qwen35_vision.hpp — Wave-14B: the Qwen3.5 / Qwen3.6 / Qwen3.8-VL image encoder for Qwen35Graph (mmproj GGUF,
// clip.projector_type "qwen3vl_merger"): an 8-bit RGB picture -> n_merged rows of projection_dim floats that the text
// model reads in place of token embeddings (Qwen35Graph::add_picture).
//
// Clean-room for b70::Qwen35Graph. The math follows the published Qwen3-VL vision tower (HF transformers
// Qwen3VLVisionModel) and llama.cpp clip.cpp build_qwen3vl. Dimensions below describe the default tower:
//   - picture: smart-resized (Keys bicubic, half-pixel centres) to multiples of patch x merge = 32 per side, at most
//     B70_QWEN35_VISION_MAX_TOKENS (default (image_size / 32)^2 = 576) merged rows; (v / 255 - 0.5) / 0.5;
//   - patches in 2 x 2 block-major order: patch p = ((by * gw2 + bx) * 2 + dy) * 2 + dx (gw2 = gw / 2), so the
//     final merge is a contiguous reshape [n, 1152] -> [n / 4, 4608];
//   - patch embedding: the two temporal conv slices summed once at load (a still picture repeats its frame), a
//     [1152, 768] F32 matrix over (channel, ky, kx), + bias, + the 48 x 48 learned position table bilinearly
//     interpolated with aligned corners (HF fast_pos_embed_interpolate: linspace(0, 47, g));
//   - 27 blocks: LayerNorm (eps 1e-6) -> qkv (+bias) -> 2D vision RoPE (pairs (i, i + 36); pair i < 18 rotates by
//     row * 10000^(-i / 18), pair i >= 18 by column * 10000^(-(i - 18) / 18)) -> full bidirectional attention
//     (scale 1 / sqrt(72)) -> out (+bias) + residual; LayerNorm -> up (+bias) -> GELU (tanh) -> down (+bias) + residual;
//   - merger: post LayerNorm over 1152, reshape to 4608, mm.0 (+bias) -> GELU (erf, nn.GELU) -> mm.2 (+bias).
// No deepstack (every clip.vision.is_deepstack_layers entry must be false; no v.deepstack.* tensors).
// Kernels request 128 GRFs. Scalar kernels use SIMD16 subgroups. Host staging uses ordinary pageable vectors.
// Attention and projection scratch are sized for one spatial grid, including during video encoding.

#include "dense_prefix_ckpt.hpp"
#include "vision_shm_ring_consumer.hpp"
#define B70_QWEN35_VISION_HAS_HOST_HELPERS 1

#ifndef B70_QWEN35_VISION_CPU_ONLY
#include "device.hpp"
#include "gguf.hpp"
#include "kernel_plan_config.hpp"
#include "kernels/dpas/xe2_vit_ops.hpp"
#include "kernels/dpas/xe2_vit_preproc.hpp"

#include <sycl/ext/intel/experimental/grf_size_properties.hpp>
#include <sycl/sycl.hpp>
#endif

#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#include <sys/stat.h>
#else
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include <algorithm>
#include <array>
#include <cerrno>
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

namespace b70::q35_vision {

// Defaults for older Qwen3-VL projectors without explicit tower dimensions.
inline constexpr int C = 1152, NH = 16, HD = 72, FF = 4304, NL = 27, PS = 16, MERGE = 2, GRID = 48;
inline constexpr int KP = 3 * PS * PS;          // 768 values per patch
inline constexpr int MC = C * MERGE * MERGE;    // 4608: one merged row
inline constexpr int ALIGN = PS * MERGE;        // 32 pixels per merged row side
inline constexpr int HALF = HD / 2;             // 36 rotary pairs per head
inline constexpr int SG = 16, NORM_WG = 256;
inline constexpr float EPS = 1.0e-6f;
inline constexpr int max_tokens_limit = 4096;   // merged rows per picture at most

// A picture's geometry after the smart resize: rw x rh pixels (multiples of 32), gw x gh patches, rows merged rows.
struct Geometry {
    int w = 0, h = 0, rw = 0, rh = 0, gw = 0, gh = 0, patches = 0, rows = 0;
    size_t rgb_bytes = 0;
};

// HF Qwen2-VL / Qwen3-VL smart_resize with factor 32: round each side to the factor, then scale the area into
// [min_tokens, max_tokens] x 32 x 32 keeping the aspect ratio. std::invalid_argument for an empty or extreme picture.
inline Geometry plan_geometry(int64_t w, int64_t h, int min_tokens, int max_tokens,
                              int patch_size = PS, int merge_size = MERGE) {
    if (patch_size <= 0 || merge_size <= 0 || patch_size > std::numeric_limits<int>::max() / merge_size ||
        min_tokens < 1 || max_tokens < min_tokens)
        throw std::invalid_argument("qwen35 vision: invalid geometry settings");
    const int align = patch_size * merge_size;
    if (w < 1 || h < 1) throw std::invalid_argument("qwen35 vision: empty picture");
    if (w > 16384 || h > 16384 || std::max(w, h) > 200 * std::min(w, h))
        throw std::invalid_argument("qwen35 vision: a " + std::to_string(w) + " x " + std::to_string(h) +
                                    " picture is too large or too elongated");
    const double f = align;
    const double min_px = double(min_tokens) * f * f, max_px = double(max_tokens) * f * f;
    int64_t rh = std::max<int64_t>(align, int64_t(std::nearbyint(double(h) / f)) * align);
    int64_t rw = std::max<int64_t>(align, int64_t(std::nearbyint(double(w) / f)) * align);
    if (double(rh) * double(rw) > max_px) {
        const double beta = std::sqrt(double(h) * double(w) / max_px);
        rh = std::max<int64_t>(align, int64_t(std::floor(double(h) / beta / f)) * align);
        rw = std::max<int64_t>(align, int64_t(std::floor(double(w) / beta / f)) * align);
    } else if (double(rh) * double(rw) < min_px) {
        const double beta = std::sqrt(min_px / (double(h) * double(w)));
        rh = int64_t(std::ceil(double(h) * beta / f)) * align;
        rw = int64_t(std::ceil(double(w) * beta / f)) * align;
    }
    // Rounding can leave the area one row over the cap: shrink the longer side until it fits.
    while ((rh / align) * (rw / align) > max_tokens) (rh >= rw ? rh : rw) -= align;
    if (rh > std::numeric_limits<int>::max() || rw > std::numeric_limits<int>::max() ||
        (rh / patch_size) * (rw / patch_size) > std::numeric_limits<int>::max())
        throw std::invalid_argument("qwen35 vision: resized picture exceeds supported range");
    Geometry g;
    g.w = int(w); g.h = int(h);
    g.rw = int(rw); g.rh = int(rh);
    g.gw = g.rw / patch_size; g.gh = g.rh / patch_size;
    g.patches = g.gw * g.gh;
    g.rows = g.patches / (merge_size * merge_size);
    g.rgb_bytes = size_t(w) * size_t(h) * 3;
    if (g.rows < 1 || g.rows > max_tokens) throw std::invalid_argument("qwen35 vision: picture geometry out of range");
    return g;
}

// Runtime CPUID-dispatched SHA-NI SHA-256 (with portable FIPS 180-4 fallback on non-SHA-NI / sliced-header builds).
inline bool sha256_uses_sha_ni() noexcept {
#if defined(B70_QWEN35_VISION_HAS_HOST_HELPERS)
    return ::b70::pckpt::sha_ni_supported();
#else
    return false;
#endif
}

inline std::string sha256_rgb_hex(const void* data, size_t n, bool force_scalar = false) {
#if defined(B70_QWEN35_VISION_HAS_HOST_HELPERS)
    ::b70::pckpt::Sha256 hasher(force_scalar);
    hasher.update(data, n);
    const ::b70::pckpt::Digest d = hasher.finish();
    return ::b70::pckpt::hex(d.data(), d.size());
#else
    (void)force_scalar;
    static constexpr uint32_t kK[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u};
    auto ror = [](uint32_t v, unsigned r) noexcept { return (v >> r) | (v << (32u - r)); };
    uint32_t h[8] = {0x6a09e667u, 0xbb67ae85u, 0x3c6ef372u, 0xa54ff53au,
                     0x510e527fu, 0x9b05688cu, 0x1f83d9abu, 0x5be0cd19u};
    auto compress = [&](const uint8_t* b) noexcept {
        uint32_t w[64];
        for (int i = 0; i < 16; ++i)
            w[i] = (uint32_t(b[4 * i]) << 24) | (uint32_t(b[4 * i + 1]) << 16) |
                   (uint32_t(b[4 * i + 2]) << 8) | uint32_t(b[4 * i + 3]);
        for (int i = 16; i < 64; ++i) {
            const uint32_t s0 = ror(w[i - 15], 7) ^ ror(w[i - 15], 18) ^ (w[i - 15] >> 3);
            const uint32_t s1 = ror(w[i - 2], 17) ^ ror(w[i - 2], 19) ^ (w[i - 2] >> 10);
            w[i] = w[i - 16] + s0 + w[i - 7] + s1;
        }
        uint32_t a = h[0], bb = h[1], c = h[2], d = h[3], e = h[4], f = h[5], g = h[6], hh = h[7];
        for (int i = 0; i < 64; ++i) {
            const uint32_t t1 = hh + (ror(e, 6) ^ ror(e, 11) ^ ror(e, 25)) + ((e & f) ^ (~e & g)) + kK[i] + w[i];
            const uint32_t t2 = (ror(a, 2) ^ ror(a, 13) ^ ror(a, 22)) + ((a & bb) ^ (a & c) ^ (bb & c));
            hh = g; g = f; f = e; e = d + t1; d = c; c = bb; bb = a; a = t1 + t2;
        }
        h[0] += a; h[1] += bb; h[2] += c; h[3] += d; h[4] += e; h[5] += f; h[6] += g; h[7] += hh;
    };
    const auto* p = static_cast<const uint8_t*>(data);
    size_t off = 0;
    for (; off + 64 <= n; off += 64) compress(p + off);
    uint8_t tail[128] = {};
    const size_t rem = n - off;
    if (rem) std::memcpy(tail, p + off, rem);
    tail[rem] = 0x80u;
    const size_t pad_len = (rem < 56) ? 64 : 128;
    const uint64_t bits = uint64_t(n) * 8u;
    for (int i = 0; i < 8; ++i) tail[pad_len - 8 + i] = static_cast<uint8_t>(bits >> (56 - 8 * i));
    compress(tail);
    if (pad_len == 128) compress(tail + 64);
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out(64, '0');
    for (int i = 0; i < 8; ++i) {
        for (int b = 0; b < 4; ++b) {
            const uint8_t v = static_cast<uint8_t>(h[i] >> (24 - 8 * b));
            out[size_t(8 * i + 2 * b)] = kHex[v >> 4];
            out[size_t(8 * i + 2 * b + 1)] = kHex[v & 0x0fu];
        }
    }
    return out;
#endif
}

// Exactly `bytes` bytes of an RGB file (regular, opened without blocking), OR an active zero-tempfile
// SHM ring slot bound by ScopedShmRgbSource (`IS` protocol). std::invalid_argument otherwise.
inline std::vector<uint8_t> read_rgb(const std::string& path, size_t bytes, uint64_t projector, int n_frames,
                                     int w, int h, std::string& digest, double* sha256_ms_out = nullptr) {
    // Hash in place with a fixed-width footer so a long clip needs just one RGB allocation.
    const std::array<uint64_t, 4> metadata{projector, uint64_t(n_frames), uint64_t(w), uint64_t(h)};
    if (bytes > std::numeric_limits<size_t>::max() - sizeof(metadata))
        throw std::invalid_argument("qwen35 vision: RGB file too large");

#if defined(B70_QWEN35_VISION_HAS_HOST_HELPERS)
    if (const auto* shm_src = ::b70::vision_shm::active_shm_rgb_source();
        shm_src != nullptr && shm_src->token == path) {
        if (shm_src->bytes != bytes) {
            throw std::invalid_argument("vision shm ring: slot holds " + std::to_string(shm_src->bytes) +
                                        " bytes, not the " + std::to_string(bytes) + " RGB bytes of the picture");
        }
        std::vector<uint8_t> out(bytes + sizeof(metadata));
        if (bytes > 0) std::memcpy(out.data(), shm_src->data, bytes);
        std::memcpy(out.data() + bytes, metadata.data(), sizeof(metadata));
        if (sha256_ms_out) {
            const auto t0 = std::chrono::steady_clock::now();
            digest = sha256_rgb_hex(out.data(), out.size());
            *sha256_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        } else {
            digest = sha256_rgb_hex(out.data(), out.size());
        }
        out.resize(bytes);
        return out;
    }
#endif

#ifdef _WIN32
    const int fd = ::_open(path.c_str(), _O_RDONLY | _O_BINARY);
    if (fd < 0) throw std::invalid_argument("cannot open " + path + ": " + std::strerror(errno));
    struct Closer { int fd; ~Closer() { ::_close(fd); } } closer{fd};
    struct __stat64 st {};
    if (::_fstat64(fd, &st) != 0) throw std::invalid_argument("cannot stat " + path + ": " + std::strerror(errno));
    if ((st.st_mode & _S_IFMT) != _S_IFREG) throw std::invalid_argument(path + " is not a regular file");
#else
    const int fd = ::open(path.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
    if (fd < 0) throw std::invalid_argument("cannot open " + path + ": " + std::strerror(errno));
    struct Closer { int fd; ~Closer() { ::close(fd); } } closer{fd};
    struct stat st {};
    if (::fstat(fd, &st) != 0) throw std::invalid_argument("cannot stat " + path + ": " + std::strerror(errno));
    if (!S_ISREG(st.st_mode)) throw std::invalid_argument(path + " is not a regular file");
#endif
    if (st.st_size < 0 || uint64_t(st.st_size) != uint64_t(bytes))
        throw std::invalid_argument(path + " holds " + std::to_string(int64_t(st.st_size)) + " bytes, not the " +
                                    std::to_string(bytes) + " RGB bytes of the picture");
    std::vector<uint8_t> out(bytes + sizeof(metadata));
    for (size_t off = 0; off < bytes;) {
#ifdef _WIN32
        const unsigned int chunk = static_cast<unsigned int>(std::min<size_t>(bytes - off, size_t(64) << 20));
        const int r = ::_read(fd, out.data() + off, chunk);
#else
        const ssize_t r = ::pread(fd, out.data() + off, std::min<size_t>(bytes - off, size_t(64) << 20), off_t(off));
#endif
        if (r < 0 && errno == EINTR) continue;
        if (r < 0) throw std::invalid_argument("cannot read " + path + ": " + std::strerror(errno));
        if (r == 0) throw std::invalid_argument(path + " became shorter while being read");
        off += size_t(r);
    }
    std::memcpy(out.data() + bytes, metadata.data(), sizeof(metadata));
    if (sha256_ms_out) {
        const auto t0 = std::chrono::steady_clock::now();
        digest = sha256_rgb_hex(out.data(), out.size());
        *sha256_ms_out = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    } else {
        digest = sha256_rgb_hex(out.data(), out.size());
    }
    out.resize(bytes);
    return out;
}

namespace detail {

#ifndef B70_QWEN35_VISION_CPU_ONLY

struct Props {
    auto get(sycl::ext::oneapi::experimental::properties_tag) const {
        return sycl::ext::oneapi::experimental::properties{
            sycl::ext::intel::experimental::grf_size<128>, sycl::ext::oneapi::experimental::sub_group_size<SG>};
    }
};

inline float sg_sum(sycl::sub_group sg, float v) {
    for (int o = SG / 2; o > 0; o >>= 1) v = v + sycl::permute_group_by_xor(sg, v, o);
    return v;
}
inline float wg_sum(sycl::nd_item<1> it, float v, float* slm) {
    auto sg = it.get_sub_group();
    v = sg_sum(sg, v);
    if (sg.get_local_linear_id() == 0) slm[sg.get_group_linear_id()] = v;
    sycl::group_barrier(it.get_group());
    float t = 0.0f;
    for (int i = 0; i < NORM_WG / SG; ++i) t = t + slm[i];
    sycl::group_barrier(it.get_group());
    return t;
}
inline sycl::nd_range<1> flat_range(size_t items) { return sycl::nd_range<1>((items + 255) / 256 * 256, 256); }

// Interpolate aligned corners in the same order as upload_geometry_and_pixels. Each
// patch also gathers its two axes from the exact, once-uploaded host-libm RoPE table.
struct BuildQwenGeometryKernel : Props {
    const float *table, *axis_trig;
    float *pos, *cs, *sn;
    int n, channels, grid, gh, gw, merge, half;
    float y_scale, x_scale;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_linear_id();
        if (i >= size_t(n) * channels) return;
        const int p = int(i / channels), c = int(i % channels);
        const int block = p / (merge * merge);
        const int y = block / (gw / merge) * merge + p / merge % merge;
        const int x = block % (gw / merge) * merge + p % merge;
        const float fy = gh > 1 && y == gh - 1 ? float(grid - 1) : float(y) * y_scale;
        const float fx = gw > 1 && x == gw - 1 ? float(grid - 1) : float(x) * x_scale;
        const int y0 = int(fy), x0 = int(fx);
        const int y1 = sycl::min(y0 + 1, grid - 1), x1 = sycl::min(x0 + 1, grid - 1);
        const float dy = fy - float(y0), dx = fx - float(x0);
        const float w00 = (1.0f - dy) * (1.0f - dx), w01 = (1.0f - dy) * dx;
        const float w10 = dy * (1.0f - dx), w11 = dy * dx;
        const float e00 = table[(size_t(y0) * grid + x0) * channels + c];
        const float e01 = table[(size_t(y0) * grid + x1) * channels + c];
        const float e10 = table[(size_t(y1) * grid + x0) * channels + c];
        const float e11 = table[(size_t(y1) * grid + x1) * channels + c];
        pos[i] = ((e00 * w00 + e01 * w01) + e10 * w10) + e11 * w11;
        if (c < half) {
            const int axis = c < half / 2 ? y : x;
            const size_t t = size_t(axis) * half + 2 * (c % (half / 2));
            const size_t off = size_t(p) * half + c;
            cs[off] = axis_trig[t];
            sn[off] = axis_trig[t + 1];
        }
    }
};

inline float bf16_to_f32(uint16_t u) { return sycl::bit_cast<float>(uint32_t(u) << 16); }
inline float load_w(const uint16_t* p, size_t i) { return bf16_to_f32(p[i]); }
inline float load_w(const sycl::half* p, size_t i) { return float(p[i]); }
inline float load_w(const float* p, size_t i) { return p[i]; }

// LayerNorm of rows of `cols` floats (one 256-thread work-group per row): mean, centred variance, then
// (v - mean) / sqrt(var + eps) x w + b. x may be y.
struct LayerNorm : Props {
    const float *x, *w, *b;
    float* y;
    int cols;
    sycl::local_accessor<float, 1> slm;
    void operator()(sycl::nd_item<1> it) const {
        const int r = int(it.get_group(0)), l = int(it.get_local_id(0));
        const float* xr = x + size_t(r) * size_t(cols);
        float s = 0.0f;
        for (int i = l; i < cols; i += NORM_WG) s = s + xr[i];
        const float mean = wg_sum(it, s, &slm[0]) / float(cols);
        float s2 = 0.0f;
        for (int i = l; i < cols; i += NORM_WG) { const float d = xr[i] - mean; s2 = sycl::fma(d, d, s2); }
        const float sc = 1.0f / sycl::sqrt(wg_sum(it, s2, &slm[0]) / float(cols) + EPS);
        float* yr = y + size_t(r) * size_t(cols);
        for (int i = l; i < cols; i += NORM_WG) yr[i] = ((xr[i] - mean) * sc) * w[i] + b[i];
    }
};

enum Epi { EPI_BIAS, EPI_GELU_TANH, EPI_GELU_ERF, EPI_RESIDUAL };

// y[t][r] = epi(sum_k W[r][k] x[t][k] + bias[r]) for tokens t < n; W row-major rows x cols (F16, BF16 or F32).
// A sub-group computes R x T (row, token) sums with lanes strided over k; one sum per lane after the reduction.
template <int EPI, class WT>
struct Matmul : Props {
    static constexpr int R = 4, T = 4, NSG = 4;
    static_assert(R * T == SG, "one (row, token) sum per lane");
    const WT* w;
    const float* x;
    float* y;
    const float* bias;
    int rows, cols, n, row_groups;
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id()), sgi = int(sg.get_group_linear_id());
        const int g = int(it.get_group(0)), rg = g % row_groups, t0 = (g / row_groups) * T;
        const int r0 = (rg * NSG + sgi) * R;
        if (r0 >= rows) return;   // uniform per sub-group
        const WT* wr[R];
        const float* xr[T];
#pragma unroll
        for (int r = 0; r < R; ++r) wr[r] = w + size_t(sycl::min(r0 + r, rows - 1)) * size_t(cols);
#pragma unroll
        for (int t = 0; t < T; ++t) xr[t] = x + size_t(sycl::min(t0 + t, n - 1)) * size_t(cols);
        float acc[R][T];
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < T; ++t) acc[r][t] = 0.0f;
        for (int k = lane; k < cols; k += SG) {
            float wv[R], xv[T];
#pragma unroll
            for (int r = 0; r < R; ++r) wv[r] = load_w(wr[r], size_t(k));
#pragma unroll
            for (int t = 0; t < T; ++t) xv[t] = xr[t][k];
#pragma unroll
            for (int r = 0; r < R; ++r)
#pragma unroll
                for (int t = 0; t < T; ++t) acc[r][t] = sycl::fma(wv[r], xv[t], acc[r][t]);
        }
        float mine = 0.0f;
#pragma unroll
        for (int r = 0; r < R; ++r)
#pragma unroll
            for (int t = 0; t < T; ++t) {
                const float v = sg_sum(sg, acc[r][t]);
                if (lane == r * T + t) mine = v;
            }
        const int r = r0 + lane / T, t = t0 + lane % T;
        if (t >= n || r >= rows) return;
        float* out = y + size_t(t) * size_t(rows) + size_t(r);
        const float v = mine + bias[r];
        if constexpr (EPI == EPI_BIAS) {
            *out = v;
        } else if constexpr (EPI == EPI_GELU_TANH) {
            const float u = 0.7978845608028654f * (v + 0.044715f * v * v * v);
            *out = 0.5f * v * (1.0f + sycl::tanh(u));
        } else if constexpr (EPI == EPI_GELU_ERF) {
            *out = 0.5f * v * (1.0f + sycl::erf(v * 0.70710678118654752440f));
        } else {
            *out = *out + v;
        }
    }
};

// 2D vision RoPE on Q and K of every (token, head): pairs (i, i + 36), angle tables cs / sn [n][36] from the host.
struct Rope : Props {
    float* qkv;
    const float *cs, *sn;
    int n, C, NH, HD, HALF;
    void operator()(sycl::nd_item<1> it) const {
        const size_t i = it.get_global_id(0);
        if (i >= size_t(n) * NH * HALF) return;
        const int p = int(i % HALF), h = int((i / HALF) % NH), t = int(i / (size_t(HALF) * NH));
        const float c = cs[size_t(t) * HALF + p], s = sn[size_t(t) * HALF + p];
        float* base = qkv + size_t(t) * (3 * C) + size_t(h) * HD + p;
#pragma unroll
        for (int part = 0; part < 2; ++part) {
            float* v = base + part * C;
            const float x0 = v[0], x1 = v[HALF];
            v[0] = x0 * c - x1 * s;
            v[HALF] = x0 * s + x1 * c;
        }
    }
};

// Full bidirectional attention. One sub-group: one head, NQ query rows; keys in blocks of 16 (lane = key) with an
// online softmax, then P.V with each lane holding head dims lane + 16 j (j < ND). out: [n][C].
struct Attention : Props {
    static constexpr int NQ = 2, ND = 5;
    const float* qkv;
    float* out;
    int n, qgroups, C, NH, HD, dim_tiles;
    float scale;
    void operator()(sycl::nd_item<1> it) const {
        auto sg = it.get_sub_group();
        const int lane = int(sg.get_local_linear_id());
        const size_t sgid = it.get_global_id(0) / SG;
        const int tile = int(sgid % dim_tiles);
        const int h = int((sgid / dim_tiles) % NH), qg = int(sgid / dim_tiles / NH);
        if (qg >= qgroups) return;   // uniform per sub-group
        const int q0 = qg * NQ;
        const size_t LD = size_t(3) * C;
        const float* qbase = qkv + size_t(h) * HD;
        const float* kbase = qkv + C + size_t(h) * HD;
        const float* vbase = qkv + 2 * C + size_t(h) * HD;
        size_t qoff[NQ];
#pragma unroll
        for (int i = 0; i < NQ; ++i) qoff[i] = size_t(sycl::min(q0 + i, n - 1)) * LD;
        float m[NQ], l[NQ], o[NQ][ND];
#pragma unroll
        for (int i = 0; i < NQ; ++i) {
            m[i] = -std::numeric_limits<float>::infinity();
            l[i] = 0.0f;
#pragma unroll
            for (int j = 0; j < ND; ++j) o[i][j] = 0.0f;
        }
        for (int kb = 0; kb < n; kb += SG) {
            const int key = kb + lane;
            const bool valid = key < n;
            const float* kr = kbase + size_t(sycl::min(key, n - 1)) * LD;
            float s[NQ];
#pragma unroll
            for (int i = 0; i < NQ; ++i) s[i] = 0.0f;
            for (int d = 0; d < HD; ++d) {
                const float kd = kr[d];
#pragma unroll
                for (int i = 0; i < NQ; ++i) s[i] = sycl::fma(qbase[qoff[i] + size_t(d)], kd, s[i]);
            }
#pragma unroll
            for (int i = 0; i < NQ; ++i) {
                const float si = valid ? s[i] * scale : -std::numeric_limits<float>::infinity();
                const float mnew = sycl::max(m[i], sycl::reduce_over_group(sg, si, sycl::maximum<float>()));
                const float alpha = l[i] > 0.0f ? sycl::exp(m[i] - mnew) : 0.0f;
                const float p = valid ? sycl::exp(si - mnew) : 0.0f;
                l[i] = l[i] * alpha + sycl::reduce_over_group(sg, p, sycl::plus<float>());
                m[i] = mnew;
#pragma unroll
                for (int j = 0; j < ND; ++j) o[i][j] = o[i][j] * alpha;
                s[i] = p;
            }
            const int kend = sycl::min(SG, n - kb);
            for (int kk = 0; kk < kend; ++kk) {
                const float* vr = vbase + size_t(kb + kk) * LD;
                float vd[ND];
#pragma unroll
                for (int j = 0; j < ND; ++j) {
                    const int d = (tile * ND + j) * SG + lane;
                    vd[j] = d < HD ? vr[d] : 0.0f;
                }
#pragma unroll
                for (int i = 0; i < NQ; ++i) {
                    const float pk = sycl::select_from_group(sg, s[i], kk);
#pragma unroll
                    for (int j = 0; j < ND; ++j) o[i][j] = sycl::fma(pk, vd[j], o[i][j]);
                }
            }
        }
#pragma unroll
        for (int i = 0; i < NQ; ++i) {
            if (q0 + i >= n) break;
            const float inv = 1.0f / l[i];
            float* orow = out + size_t(q0 + i) * C + size_t(h) * HD;
#pragma unroll
            for (int j = 0; j < ND; ++j) {
                const int d = (tile * ND + j) * SG + lane;
                if (d < HD) orow[d] = o[i][j] * inv;
            }
        }
    }
};

#endif  // B70_QWEN35_VISION_CPU_ONLY
}  // namespace detail

#ifndef B70_QWEN35_VISION_CPU_ONLY

class Encoder {
public:
    struct Matrix {
        const void* data;
        uint32_t type;
    };

    struct Blk {
        const float *ln1w, *ln1b, *qkvb, *ob, *ln2w, *ln2b, *upb, *downb;
        Matrix qkv, o, up, down;
    };

    // Loads and validates the mmproj; all weights and the largest picture's buffers go on dc's card (dc.alloc_dev:
    // freed with the card context). target_embd: the text model's n_embd (must equal clip.vision.projection_dim).
    Encoder(const std::string& path, DeviceContext& dc, int target_embd, DeviceContext* scratch_owner = nullptr)
        : device(scratch_owner ? *scratch_owner : dc), q(dc.q) {
        if (!dc.q.is_in_order()) throw std::invalid_argument("qwen35 vision: queue must be in-order");
        GGUFFile g(path, GGUFFile::SingleFileOnly{});
        auto si = [&](const char* k) -> int64_t {
            const auto it = g.meta_i.find(k);
            if (it == g.meta_i.end()) throw std::runtime_error(std::string("qwen35 vision: ") + path + " lacks " + k);
            return it->second;
        };
        auto pt = g.meta_s.find("clip.vision.projector_type");
        if (pt == g.meta_s.end()) pt = g.meta_s.find("clip.projector_type");
        if (pt == g.meta_s.end() || pt->second != "qwen3vl_merger")
            throw std::runtime_error("qwen35 vision: " + path + " is not a Qwen3-VL image encoder (clip.projector_type "
                                     "qwen3vl_merger)");
        if (si("clip.has_vision_encoder") != 1)
            throw std::runtime_error("qwen35 vision: " + path + " has no vision encoder (clip.has_vision_encoder)");
        auto dim = [&](const char* key, int fallback) {
            const auto it = g.meta_i.find(key);
            const int64_t v = it == g.meta_i.end() ? fallback : it->second;
            if (v < 1 || v > std::numeric_limits<int>::max())
                throw std::runtime_error(std::string("qwen35 vision: invalid dimension ") + key);
            return int(v);
        };
        C = dim("clip.vision.embedding_length", q35_vision::C);
        NH = dim("clip.vision.attention.head_count", q35_vision::NH);
        FF = dim("clip.vision.feed_forward_length", q35_vision::FF);
        NL = dim("clip.vision.block_count", q35_vision::NL);
        PS = dim("clip.vision.patch_size", q35_vision::PS);
        MERGE = dim("clip.vision.spatial_merge_size", q35_vision::MERGE);
        if (C % NH || (C / NH) % 4)
            throw std::runtime_error("qwen35 vision: each head needs two equal sets of rotary pairs");
        HD = C / NH;
        HALF = HD / 2;
        auto product = [](int a, int b) {
            if (a > std::numeric_limits<int>::max() / b)
                throw std::runtime_error("qwen35 vision: dimension product exceeds supported range");
            return a * b;
        };
        const int align = product(PS, MERGE);
        KP = product(product(3, PS), PS);
        MC = product(product(C, MERGE), MERGE);
        product(2, KP);   // temporal pair patch width
        product(KP, C);  // patch dequantization count
        product(3, C);   // packed QKV width
        const int image_size = dim("clip.vision.image_size", product(q35_vision::GRID, PS));
        if (image_size < align || image_size % align) throw std::runtime_error("qwen35 vision: bad image_size");
        GRID = image_size / PS;
        const int64_t projection_dim = si("clip.vision.projection_dim");
        if (projection_dim != target_embd || target_embd < 1)
            throw std::runtime_error("qwen35 vision: projection_dim " + std::to_string(projection_dim) +
                                     " does not match the text model's n_embd " + std::to_string(target_embd));
        proj = target_embd;
        if (const auto it = g.meta_i.find("clip.use_gelu"); it != g.meta_i.end() && it->second != 1)
            throw std::runtime_error("qwen35 vision: only clip.use_gelu = true is implemented");
        if (const auto it = g.meta_f.find("clip.vision.attention.layer_norm_epsilon");
            it != g.meta_f.end() && float(it->second) != EPS)
            throw std::runtime_error("qwen35 vision: layer_norm_epsilon is not 1e-6");
        if (const auto it = g.meta_ia.find("clip.vision.is_deepstack_layers"); it != g.meta_ia.end())
            for (int64_t v : it->second)
                if (v != 0) throw std::runtime_error("qwen35 vision: deepstack layers are not implemented");
        for (const auto& [name, ti] : g.tensors)
            if (name.rfind("v.deepstack", 0) == 0) throw std::runtime_error("qwen35 vision: deepstack tensors present");
        const int64_t gside = image_size / align;
        const int def_max = gside > 64 ? max_tokens_limit : int(std::min<int64_t>(max_tokens_limit, gside * gside));
        max_tokens = env_tokens("B70_QWEN35_VISION_MAX_TOKENS", def_max);
        min_tokens = std::min(max_tokens, env_tokens("B70_QWEN35_VISION_MIN_TOKENS", 1));

        product(product(max_tokens, MERGE), MERGE);  // Geometry::patches is an int

        std::vector<uint8_t> stage(size_t(8) << 20);
        const std::initializer_list<uint32_t> weight_types{GGML_F32, GGML_F16, GGML_BF16};
        auto check = [&](const std::string& name, std::initializer_list<uint32_t> types,
                         std::initializer_list<uint64_t> shape) -> const TensorInfo& {
            const TensorInfo* t = g.find(name);
            if (!t) throw std::runtime_error("qwen35 vision: missing " + name);
            if (std::find(types.begin(), types.end(), t->type) == types.end())
                throw std::runtime_error("qwen35 vision: " + name + " has an unexpected type " + std::to_string(t->type));
            if (t->n_dims != shape.size()) throw std::runtime_error("qwen35 vision: " + name + " has an unexpected rank");
            size_t i = 0, count = 1;
            for (uint64_t ne : shape) {
                if (t->ne[i++] != ne) throw std::runtime_error("qwen35 vision: " + name + " has an unexpected shape");
                count *= size_t(ne);
            }
            if (t->nbytes != count * ggml_block_bytes(t->type) || !t->host_ptr)
                throw std::runtime_error("qwen35 vision: " + name + " has an unexpected size");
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
        auto vec = [&](const std::string& name, uint64_t n) {
            const auto& t = check(name, {GGML_F32}, {n});
            return static_cast<const float*>(put(t.host_ptr, t.nbytes));
        };
        auto mat = [&](const std::string& name, uint64_t cols, uint64_t rows) {
            const auto& t = check(name, weight_types, {cols, rows});
            return Matrix{put(t.host_ptr, t.nbytes), t.type};
        };
        // Keep separate temporal kernels for video and the original pre-summed kernel for still pictures.
        {
            const auto& t0 = check("v.patch_embd.weight", weight_types, {uint64_t(PS), uint64_t(PS), 3, uint64_t(C)});
            std::vector<float> a(size_t(C) * KP), b(size_t(C) * KP);
            dequant_row(t0.type, t0.host_ptr, a.data(), C * KP);
            if (g.find("v.patch_embd.weight.1")) {
                const auto& t1 = check("v.patch_embd.weight.1", weight_types, {uint64_t(PS), uint64_t(PS), 3, uint64_t(C)});
                dequant_row(t1.type, t1.host_ptr, b.data(), C * KP);
            } else {
                b = a;
            }
            std::vector<float> pairs(a.size() * 2);
            for (int c = 0; c < C; ++c) {
                const size_t row = size_t(c) * KP;
                std::copy_n(a.data() + row, KP, pairs.data() + 2 * row);
                std::copy_n(b.data() + row, KP, pairs.data() + 2 * row + KP);
            }
            patch_w2 = static_cast<const float*>(put(pairs.data(), pairs.size() * sizeof(float)));
            for (size_t i = 0; i < a.size(); ++i) a[i] = a[i] + b[i];
            patch_w = static_cast<const float*>(put(a.data(), a.size() * sizeof(float)));
        }
        patch_b = vec("v.patch_embd.bias", C);
        {
            const int count = product(product(GRID, GRID), C);
            const auto& t = check("v.position_embd.weight", weight_types, {uint64_t(C), uint64_t(GRID) * GRID});
            pos_host.resize(size_t(count));
            dequant_row(t.type, t.host_ptr, pos_host.data(), count);
            if (use_gpu_preproc) {
                d_pos_table = static_cast<const float*>(put(pos_host.data(), pos_host.size() * sizeof(float)));
                std::vector<float>().swap(pos_host);
                // One merged row spans MERGE patches per axis, so no accepted
                // grid axis can exceed max_tokens * MERGE coordinates.
                const int extent = max_tokens * MERGE;
                std::vector<float> trig(size_t(extent) * HALF);
                std::vector<float> inv(size_t(HALF / 2));
                for (int j = 0; j < HALF / 2; ++j)
                    inv[j] = 1.0f / std::pow(10000.0f, float(2 * j) / float(HALF));
                for (int a = 0; a < extent; ++a)
                    for (int j = 0; j < HALF / 2; ++j) {
                        const float angle = float(a) * inv[j];
                        const size_t t = size_t(a) * HALF + 2 * j;
                        trig[t] = float(std::cos(double(angle)));
                        trig[t + 1] = float(std::sin(double(angle)));
                    }
                d_axis_trig = static_cast<const float*>(put(trig.data(), trig.size() * sizeof(float)));
            }
        }
        post_w = vec("v.post_ln.weight", C);
        post_b = vec("v.post_ln.bias", C);
        mm0 = mat("mm.0.weight", MC, MC);
        mm0b = vec("mm.0.bias", MC);
        mm2 = mat("mm.2.weight", MC, uint64_t(proj));
        mm2b = vec("mm.2.bias", uint64_t(proj));
        if (size_t(NL) > g.tensors.size() / 12) throw std::runtime_error("qwen35 vision: incomplete block weights");
        blocks.resize(NL);
        for (int l = 0; l < NL; ++l) {
            const std::string p = "v.blk." + std::to_string(l) + ".";
            Blk& b = blocks[size_t(l)];
            b.ln1w = vec(p + "ln1.weight", C);
            b.ln1b = vec(p + "ln1.bias", C);
            b.qkv = mat(p + "attn_qkv.weight", C, 3 * C);
            b.qkvb = vec(p + "attn_qkv.bias", 3 * C);
            b.o = mat(p + "attn_out.weight", C, C);
            b.ob = vec(p + "attn_out.bias", C);
            b.ln2w = vec(p + "ln2.weight", C);
            b.ln2b = vec(p + "ln2.bias", C);
            b.up = mat(p + "ffn_up.weight", C, FF);
            b.upb = vec(p + "ffn_up.bias", FF);
            b.down = mat(p + "ffn_down.weight", FF, C);
            b.downb = vec(p + "ffn_down.bias", C);
        }
        // Buffers for the largest picture allowed.
        const size_t np = size_t(max_tokens) * MERGE * MERGE;
        auto buf = [&](size_t count) {
            dev_bytes += count * sizeof(float);
            return dc.alloc_dev<float>(count);
        };
        d_pix = buf(np * KP);
        d_x = buf(np * C);
        d_pos_cache = buf(np * C);
        d_xn = buf(np * C);
        d_qkv = buf(np * 3 * C);
        d_att = buf(np * C);
        const size_t ff_count = np * std::max(FF, C);
        ff_bytes = ff_count * sizeof(float);
        d_ff = buf(ff_count);   // FFN hidden, then the merger's [rows][4608] (np / 4 x 4608 = np x 1152)
        d_cs = buf(np * HALF);
        d_sn = buf(np * HALF);
        d_out = buf(size_t(max_tokens) * size_t(proj));
        q.wait_and_throw();
        // Projector identity (pictures cached by content are bound to it): FNV-1a over the file's tensor bytes sample.
        uint64_t hsh = 1469598103934665603ull;
        auto mix = [&](const void* p, size_t n) {
            const auto* c = static_cast<const uint8_t*>(p);
            for (size_t i = 0; i < n; ++i) hsh = (hsh ^ c[i]) * 1099511628211ull;
        };
        mix(path.data(), path.size());
        mix(&g.file.size, sizeof(g.file.size));
        identity = hsh;
    }

    int max_picture_rows() const { return max_tokens; }
    int merge_size() const { return MERGE; }
    float* device_output_scratch() const { return d_out; }
    int projection_dim() const { return proj; }
    size_t device_bytes() const { return dev_bytes + d_preproc_extra.capacity_bytes() + taps.capacity_bytes(); }
    double last_seconds() const { return last_s; }
    // Wave-16U: tagged while the XMX GEMMs run 1-pass (balanced / speed), so a mode switch never reuses rows.
    uint64_t projector_identity() const {
        return (use_xmx && ::b70::vit_fast_fp16_enabled()) ? ::b70::vit_fast_fp16_identity(identity) : identity;
    }
    Geometry geometry(int w, int h) const { return plan_geometry(w, h, min_tokens, max_tokens, PS, MERGE); }

    // device_out is an optional caller-owned [rows][proj] allocation in this queue's context.
    // The final projection writes there directly. Otherwise return the rows in pageable host memory.
    int encode(const uint8_t* rgb, size_t rgb_len, int w, int h, std::vector<float>& out, float* device_out = nullptr) {
        vit_preproc::DrainOnThrow drain(q, taps);
        const auto t_start = std::chrono::steady_clock::now();
        const Geometry geo = geometry(w, h);
        if (!rgb || rgb_len != geo.rgb_bytes) throw std::invalid_argument("qwen35 vision: RGB data of the wrong size");
        if (use_gpu_preproc) prepare_gpu_geometry(geo);
        project_pair(geo, rgb, nullptr, device_out ? device_out : d_out);
        const int rows = geo.rows;
        if (device_out) {
            q.wait_and_throw();
            out.clear();
            last_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
            cached_gh_ = geo.gh;
            cached_gw_ = geo.gw;
            return rows;
        }
        out.resize(size_t(rows) * size_t(proj));
        const size_t output_bytes = out.size() * sizeof(float);
        auto copy = q.memcpy(out.data(), d_out, output_bytes);
        q.wait_and_throw();
        if (b70_prof_enabled()) {
            try {
                const auto start = copy.get_profiling_info<sycl::info::event_profiling::command_start>();
                const auto end = copy.get_profiling_info<sycl::info::event_profiling::command_end>();
                if (end >= start) {
                    std::fprintf(stderr, "[B70_PROF:qwen35_vision] image_d2h bytes=%zu gpu_us=%.3f\n",
                                 output_bytes, static_cast<double>(end - start) * 1e-3);
                }
            } catch (...) {
                // Timing unavailable; do not turn a successful copy into a failed image.
            }
        }
        last_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        cached_gh_ = geo.gh;
        cached_gw_ = geo.gw;
        return rows;
    }

    int encode_video(const uint8_t* rgb, size_t rgb_len, int n_frames, int w, int h,
                     std::vector<float>& out, float* device_out = nullptr) {
        vit_preproc::DrainOnThrow drain(q, taps);
        if (n_frames == 1) return encode(rgb, rgb_len, w, h, out, device_out);
        if (n_frames < 2 || n_frames > 128) throw std::invalid_argument("qwen35 vision: expected 1..128 frames");
        const auto t_start = std::chrono::steady_clock::now();
        const Geometry geo = geometry(w, h);
        if (!rgb || rgb_len != size_t(n_frames) * geo.rgb_bytes)
            throw std::invalid_argument("qwen35 vision: video RGB data of the wrong size");
        // QKV is dead until the patch projection finishes on our in-order queue.
        if (!d_pix2) {
            if (3 * C >= 2 * KP) {
                d_pix2 = d_qkv;
            } else {
                const size_t count = size_t(max_tokens) * MERGE * MERGE * 2 * KP;
                d_pix2 = device.alloc_dev<float>(count);
                dev_bytes += count * sizeof(float);
            }
        }
        const int grid_t = (n_frames + 1) / 2;
        const size_t elements = size_t(geo.rows) * proj;
        if (device_out) out.clear();
        else out.resize(size_t(grid_t) * elements);
        if (use_gpu_preproc) prepare_gpu_geometry(geo);
        for (int ti = 0; ti < grid_t; ++ti) {
            const int f0 = 2 * ti, f1 = std::min(f0 + 1, n_frames - 1);
            const size_t offset = size_t(ti) * elements;
            project_pair(geo, rgb + size_t(f0) * geo.rgb_bytes, rgb + size_t(f1) * geo.rgb_bytes,
                         device_out ? device_out + offset : d_out);
            if (!device_out) q.memcpy(out.data() + offset, d_out, elements * sizeof(float));
        }
        q.wait_and_throw();
        cached_gh_ = geo.gh;
        cached_gw_ = geo.gw;
        last_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
        return grid_t * geo.rows;
    }

private:
    DeviceContext& device;
    sycl::queue& q;
    int C, NH, HD, HALF, FF, NL, PS, MERGE, GRID, KP, MC;
    int cached_gh_ = 0, cached_gw_ = 0;
    float* d_pos_cache = nullptr;
    const bool use_xmx = kernel_plan::vit_xmx_enabled();
    const bool use_gpu_preproc = kernel_plan::vit_gpu_preproc_enabled();
    const float *d_pos_table = nullptr, *d_axis_trig = nullptr;
    vit_preproc::DeviceBytes d_preproc_extra;
    vit_preproc::TapCache taps;
    int proj = 0, max_tokens = 0, min_tokens = 1;
    size_t dev_bytes = 0, ff_bytes = 0;
    double last_s = 0.0;
    uint64_t identity = 0;
    const float *patch_w = nullptr, *patch_w2 = nullptr, *patch_b = nullptr, *post_w = nullptr, *post_b = nullptr;
    const float *mm0b = nullptr, *mm2b = nullptr;
    Matrix mm0{}, mm2{};
    std::vector<float> pos_host;   // [GRID * GRID][C], ordinary pageable RAM
    std::vector<Blk> blocks;
    float *d_pix = nullptr, *d_x = nullptr, *d_xn = nullptr, *d_qkv = nullptr, *d_att = nullptr, *d_ff = nullptr;
    float* d_pix2 = nullptr;
    float *d_cs = nullptr, *d_sn = nullptr, *d_out = nullptr;

    void prepare_gpu_geometry(const Geometry& geo) {
        taps.prepare(device, q, geo.w, geo.h, geo.rw, geo.rh, vit_preproc::Filter::Bicubic);
        if (geo.gh == cached_gh_ && geo.gw == cached_gw_) return;
        // Mark the new geometry valid only after the encode's final queue wait.
        cached_gh_ = cached_gw_ = 0;
        const float y_scale = geo.gh > 1 ? float(GRID - 1) / float(geo.gh - 1) : 0.0f;
        const float x_scale = geo.gw > 1 ? float(GRID - 1) / float(geo.gw - 1) : 0.0f;
        q.parallel_for(detail::flat_range(size_t(geo.patches) * C),
                       detail::BuildQwenGeometryKernel{{}, d_pos_table, d_axis_trig, d_pos_cache, d_cs, d_sn,
                                                       geo.patches, C, GRID, geo.gh, geo.gw, MERGE, HALF,
                                                       y_scale, x_scale});
    }

    void prepare_gpu_pixels(const Geometry& geo, const uint8_t* frame0, const uint8_t* frame1, float* pixels) {
        // One staging slice suffices for both frames. The in-order queue consumes
        // each slice into its own patch columns before accepting the next copy.
        const size_t tmp_bytes = geo.w == geo.rw ? 0 : size_t(geo.h) * geo.rw * 3;
        const size_t needed = geo.rgb_bytes + tmp_bytes;
        uint8_t* d_rgb = needed <= ff_bytes ? reinterpret_cast<uint8_t*>(d_ff)
                                            : d_preproc_extra.reserve(device, needed);
        uint8_t* d_tmp = tmp_bytes ? d_rgb + geo.rgb_bytes : nullptr;
        const int cols = frame1 ? 2 * KP : KP;
        auto stage = [&](const uint8_t* frame, int offset) {
            q.memcpy(d_rgb, frame, geo.rgb_bytes);
            vit_preproc::PatchSpec spec{PS, MERGE, cols, offset};
            vit_preproc::patchify(q, d_rgb, d_tmp, pixels, geo.w, geo.h, geo.rw, geo.rh, spec, taps);
        };
        stage(frame0, 0);
        if (frame1) stage(frame1, KP);
    }

    void prepare_cpu_pixels(const Geometry& geo, const uint8_t* frame0, const uint8_t* frame1, float* pixels) {
        const int n = geo.patches, gw2 = geo.gw / MERGE;
        // Patch order: MERGE x MERGE block-major. pyx[p] = (row, column) of patch p in the patch grid.
        std::vector<int> py(static_cast<size_t>(n)), px(static_cast<size_t>(n));
        for (int by = 0, p = 0; by < geo.gh / MERGE; ++by)
            for (int bx = 0; bx < gw2; ++bx)
                for (int dy = 0; dy < MERGE; ++dy)
                    for (int dx = 0; dx < MERGE; ++dx, ++p) {
                        py[size_t(p)] = by * MERGE + dy;
                        px[size_t(p)] = bx * MERGE + dx;
                    }
        // Resized, normalized patches: [n][temporal slice][channel][ky][kx].
        const int cols = frame1 ? 2 * KP : KP;
        std::vector<float> pix(size_t(n) * cols);
        std::vector<float> plane(size_t(geo.rw) * geo.rh * 3);
        auto patchify = [&](const uint8_t* frame, int offset) {
            resize_bicubic(frame, geo.w, geo.h, geo.rw, geo.rh, plane.data());
            for (int p = 0; p < n; ++p) {
                float* dst = pix.data() + size_t(p) * cols + offset;
                for (int c = 0; c < 3; ++c)
                    for (int ky = 0; ky < PS; ++ky)
                        for (int kx = 0; kx < PS; ++kx) {
                            const size_t yy = size_t(py[size_t(p)] * PS + ky), xx = size_t(px[size_t(p)] * PS + kx);
                            const float v = plane[(yy * size_t(geo.rw) + xx) * 3 + size_t(c)];
                            dst[c * PS * PS + ky * PS + kx] = (v / 255.0f - 0.5f) / 0.5f;
                        }
            }
        };
        patchify(frame0, 0);
        if (frame1) patchify(frame1, KP);
        if (geo.gh != cached_gh_ || geo.gw != cached_gw_) {
            upload_geometry_and_pixels(geo, py, px, pix, pixels);
        } else {
            q.memcpy(pixels, pix.data(), pix.size() * sizeof(float)).wait_and_throw();
        }
    }

    // One temporal patch projection followed by the spatial ViT and merger. Every pair uses the same 2D RoPE grid.
    void project_pair(const Geometry& geo, const uint8_t* frame0, const uint8_t* frame1, float* output) {
        const int n = geo.patches, cols = frame1 ? 2 * KP : KP;
        float* pixels = frame1 ? d_pix2 : d_pix;
        if (use_gpu_preproc) prepare_gpu_pixels(geo, frame0, frame1, pixels);
        else prepare_cpu_pixels(geo, frame0, frame1, pixels);
        q.memcpy(d_x, d_pos_cache, size_t(n) * C * sizeof(float));

        // x = pos + (patch conv + bias).
        matmul<detail::EPI_RESIDUAL>(frame1 ? patch_w2 : patch_w, pixels, d_x, patch_b, C, cols, n);
        const float scale = 1.0f / std::sqrt(float(HD));
        const int qgroups = (n + detail::Attention::NQ - 1) / detail::Attention::NQ;
        for (const Blk& b : blocks) {
            layer_norm(d_x, b.ln1w, b.ln1b, d_xn, n, C);
            matmul<detail::EPI_BIAS>(b.qkv, d_xn, d_qkv, b.qkvb, 3 * C, C, n);
            q.parallel_for(detail::flat_range(size_t(n) * NH * HALF), detail::Rope{{}, d_qkv, d_cs, d_sn, n, C, NH, HD, HALF});
            if (use_xmx && (HD == 64 || HD == 72)) {
                vit_xe2::attention(q, d_qkv, d_qkv + C, d_qkv + 2 * C, d_att, n, NH, HD, 3 * C, scale,
                                   d_ff, ff_bytes);
            } else {
                const int tile = detail::Attention::ND * SG;
                const int dim_tiles = 1 + (HD - 1) / tile;
                const size_t sgs = size_t(qgroups) * NH * dim_tiles;
                q.parallel_for(sycl::nd_range<1>((sgs + 3) / 4 * 4 * SG, 4 * SG),
                               detail::Attention{{}, d_qkv, d_att, n, qgroups, C, NH, HD, dim_tiles, scale});
            }
            matmul<detail::EPI_RESIDUAL>(b.o, d_att, d_x, b.ob, C, C, n);
            layer_norm(d_x, b.ln2w, b.ln2b, d_xn, n, C);
            matmul<detail::EPI_GELU_TANH>(b.up, d_xn, d_ff, b.upb, FF, C, n);
            matmul<detail::EPI_RESIDUAL>(b.down, d_ff, d_x, b.downb, C, FF, n);
        }
        // Merger: normalize patches, group adjacent MERGE x MERGE patches, then project.
        layer_norm(d_x, post_w, post_b, d_xn, n, C);
        const int rows = geo.rows;
        matmul<detail::EPI_GELU_ERF>(mm0, d_xn, d_ff, mm0b, MC, MC, rows);
        matmul<detail::EPI_BIAS>(mm2, d_ff, output, mm2b, proj, MC, rows);
    }

    void upload_geometry_and_pixels(const Geometry& geo, const std::vector<int>& py, const std::vector<int>& px,
                                    const std::vector<float>& pix, float* d_pixels) {
        const int n = geo.patches;
        cached_gh_ = cached_gw_ = 0;  // a partial upload must never match the previous entry
        // Position table, bilinear with aligned corners (HF fast_pos_embed_interpolate), in patch order.
        std::vector<float> posv(size_t(n) * C);
        auto lin = [this](int i, int g) {
            if (g <= 1) return 0.0f;
            if (i == g - 1) return float(GRID - 1);
            return float(i) * (float(GRID - 1) / float(g - 1));
        };
        for (int p = 0; p < n; ++p) {
            const float fy = lin(py[size_t(p)], geo.gh), fx = lin(px[size_t(p)], geo.gw);
            const int y0 = int(fy), x0 = int(fx);
            const int y1 = std::min(y0 + 1, GRID - 1), x1 = std::min(x0 + 1, GRID - 1);
            const float dy = fy - float(y0), dx = fx - float(x0);
            const float w00 = (1.0f - dy) * (1.0f - dx), w01 = (1.0f - dy) * dx, w10 = dy * (1.0f - dx), w11 = dy * dx;
            const float* e00 = pos_host.data() + (size_t(y0) * GRID + x0) * C;
            const float* e01 = pos_host.data() + (size_t(y0) * GRID + x1) * C;
            const float* e10 = pos_host.data() + (size_t(y1) * GRID + x0) * C;
            const float* e11 = pos_host.data() + (size_t(y1) * GRID + x1) * C;
            float* dst = posv.data() + size_t(p) * C;
            for (int c = 0; c < C; ++c) dst[c] = ((e00[c] * w00 + e01[c] * w01) + e10[c] * w10) + e11[c] * w11;
        }
        // RoPE tables: pair i < 18 by the patch row, i >= 18 by the patch column; inv_freq_j = 10000^(-2j / 36).
        std::vector<float> cs(size_t(n) * HALF), sn(size_t(n) * HALF);
        std::vector<float> inv(size_t(HALF / 2));
        for (int j = 0; j < HALF / 2; ++j) inv[j] = 1.0f / std::pow(10000.0f, float(2 * j) / float(HALF));
        // Each float angle depends on one axis coordinate, not on the patch.
        // Keep the original conversion points and scatter in the same patch order.
        const auto axis_trig = [&](int extent) {
            std::vector<std::array<float, 2>> table(size_t(extent) * (HALF / 2));
            for (int a = 0; a < extent; ++a)
                for (int j = 0; j < HALF / 2; ++j) {
                    const float ang = float(a) * inv[j];
                    table[size_t(a) * (HALF / 2) + size_t(j)] = {
                        float(std::cos(double(ang))), float(std::sin(double(ang)))
                    };
                }
            return table;
        };
        const auto row_trig = axis_trig(geo.gh), col_trig = axis_trig(geo.gw);
        for (int p = 0; p < n; ++p)
            for (int j = 0; j < HALF / 2; ++j) {
                const auto& row = row_trig[size_t(py[size_t(p)]) * (HALF / 2) + size_t(j)];
                const auto& col = col_trig[size_t(px[size_t(p)]) * (HALF / 2) + size_t(j)];
                const size_t off = size_t(p) * HALF + size_t(j);
                cs[off] = row[0];
                sn[off] = row[1];
                cs[off + HALF / 2] = col[0];
                sn[off + HALF / 2] = col[1];
            }
        q.memcpy(d_pixels, pix.data(), pix.size() * sizeof(float)).wait_and_throw();
        try {
            q.memcpy(d_pos_cache, posv.data(), posv.size() * sizeof(float));
            q.memcpy(d_cs, cs.data(), cs.size() * sizeof(float));
            q.memcpy(d_sn, sn.data(), sn.size() * sizeof(float)).wait_and_throw();
        } catch (...) {
            q.wait();  // finish previously submitted copies before releasing their host vectors
            throw;
        }
        cached_gh_ = geo.gh;
        cached_gw_ = geo.gw;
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

    // PIL RGB BICUBIC uses a separable Keys filter (a = -0.5), widening its support for downsampling.
    static void resize_bicubic(const uint8_t* src, int w, int h, int ow, int oh, float* dst) {
        if (w == ow && h == oh) {
            std::copy_n(src, size_t(w) * size_t(h) * 3, dst);
            return;
        }
        constexpr int bits = 22;  // PIL's fixed-point precision for RGB8, rounded and clipped after each pass
        struct Taps {
            int first;
            std::vector<int> weights;
        };
        auto make_taps = [](int input, int output) {
            const double scale = double(input) / output;
            const double radius = std::max(1.0, scale), inv_radius = 1.0 / radius;
            std::vector<Taps> taps(static_cast<size_t>(output));
            std::vector<double> raw;
            for (int i = 0; i < output; ++i) {
                const double center = (i + 0.5) * scale;
                auto& t = taps[i];
                t.first = std::max(0, int(center - 2.0 * radius + 0.5));
                const int end = std::min(input, int(center + 2.0 * radius + 0.5));
                raw.clear();
                double total = 0.0;
                for (int j = t.first; j < end; ++j) {
                    const double x = std::abs((j + 0.5 - center) * inv_radius);
                    double weight = 0.0;
                    if (x < 1.0) weight = ((1.5 * x - 2.5) * x) * x + 1.0;
                    else if (x < 2.0) weight = -0.5 * (((x - 5.0) * x + 8.0) * x - 4.0);
                    raw.push_back(weight);
                    total += weight;
                }
                // Renormalize the truncated kernel at image boundaries.
                t.weights.reserve(raw.size());
                for (double weight : raw)
                    t.weights.push_back(int(std::round((weight / total) * (1 << bits))));
            }
            return taps;
        };
        auto filter = [](const uint8_t* line, size_t stride, const Taps& taps, auto* pixel) {
            constexpr int half = 1 << (bits - 1);
            int sum[3] = {half, half, half};
            for (size_t k = 0; k < taps.weights.size(); ++k) {
                const uint8_t* p = line + (size_t(taps.first) + k) * stride;
                for (int c = 0; c < 3; ++c) sum[c] += p[c] * taps.weights[k];
            }
            for (int c = 0; c < 3; ++c) pixel[c] = std::clamp(sum[c] >> bits, 0, 255);
        };
        const auto horizontal = make_taps(w, ow), vertical = make_taps(h, oh);
        const size_t stride = size_t(ow) * 3;
        std::vector<uint8_t> tmp(size_t(h) * stride);
        for (int y = 0; y < h; ++y)
            for (int x = 0; x < ow; ++x)
                filter(src + size_t(y) * w * 3, 3, horizontal[x], tmp.data() + size_t(y) * stride + x * 3);
        for (int y = 0; y < oh; ++y)
            for (int x = 0; x < ow; ++x)
                filter(tmp.data() + x * 3, stride, vertical[y], dst + size_t(y) * stride + x * 3);
    }

    void layer_norm(const float* x, const float* w, const float* b, float* y, int n, int cols) {
        q.submit([&](sycl::handler& hd) {
            sycl::local_accessor<float, 1> slm(sycl::range<1>(NORM_WG / SG), hd);
            hd.parallel_for(sycl::nd_range<1>(size_t(n) * NORM_WG, NORM_WG), detail::LayerNorm{{}, x, w, b, y, cols, slm});
        });
    }

    template <int EPI, class WT>
    void matmul(const WT* w, const float* x, float* y, const float* bias, int rows, int cols, int n) {
        if (use_xmx && cols % 16 == 0 && rows % 16 == 0) {
            constexpr auto activation = EPI == detail::EPI_GELU_TANH ? vit_xe2::Activation::gelu_tanh :
                                        EPI == detail::EPI_GELU_ERF ? vit_xe2::Activation::gelu_erf :
                                                                     vit_xe2::Activation::none;
            vit_xe2::matmul(q, w, x, y, bias, nullptr, rows, cols, n, EPI == detail::EPI_RESIDUAL, activation,
                            ::b70::vit_fast_fp16_enabled());
            return;
        }
        using K = detail::Matmul<EPI, WT>;
        const int row_groups = (rows + K::R * K::NSG - 1) / (K::R * K::NSG);
        const int tiles = (n + K::T - 1) / K::T;
        q.parallel_for(sycl::nd_range<1>(size_t(tiles) * size_t(row_groups) * K::NSG * SG, K::NSG * SG),
                       K{{}, w, x, y, bias, rows, cols, n, row_groups});
    }

    template <int EPI>
    void matmul(Matrix w, const float* x, float* y, const float* bias, int rows, int cols, int n) {
        switch (w.type) {
            case GGML_F16:  return matmul<EPI>(static_cast<const sycl::half*>(w.data), x, y, bias, rows, cols, n);
            case GGML_BF16: return matmul<EPI>(static_cast<const uint16_t*>(w.data), x, y, bias, rows, cols, n);
            case GGML_F32:  return matmul<EPI>(static_cast<const float*>(w.data), x, y, bias, rows, cols, n);
            default: throw std::logic_error("qwen35 vision: invalid matrix dtype");
        }
    }
};

// ---- Wave-15G: native 3D M-RoPE for the text model's picture rows (Qwen35Graph, B70_QWEN35_MROPE, default 1) ----
// GGUF: qwen35.rope.dimension_sections = [11, 11, 10, 0] with rope.dimension_count = 64 (key_length 256) on
// Qwen3.8-27B Q8_0. llama.cpp llama_model_rope_type gives QWEN35 / QWEN35MOE / QWEN3VL LLAMA_ROPE_TYPE_IMROPE
// (interleaved) and QWEN2VL MROPE (contiguous). ggml_mrope_cache_init picks the position axis of rotary pair i from
// sector = i % (s0 + s1 + s2 + s3):
//   interleaved: sector % 3 == 1 && sector < 3 s1 -> h; sector % 3 == 2 && sector < 3 s2 -> w;
//                sector % 3 == 0 && sector < 3 s0 -> t; otherwise e
//   contiguous:  [0, s0) t, [s0, s0 + s1) h, [s0 + s1, s0 + s1 + s2) w, otherwise e
// [11, 11, 10, 0] interleaved over 32 pairs: t = 0, 3, ..., 30 (11), h = 1, 4, ..., 31 (11), w = 2, 5, ..., 29 (10).
// Pair i keeps its 1D frequency theta^(-2 i / rope_dim); only its position is per axis, so a row with
// t == h == w == e rotates exactly as the 1D rope does at that position.
inline constexpr int MROPE_AXES = 4;   // t, h, w, e (e: the fourth ggml section; Qwen3-VL leaves it empty)

inline constexpr int mrope_axis(int i, int s0, int s1, int s2, int s3, bool interleaved) noexcept {
    const int sector = i % (s0 + s1 + s2 + s3);
    if (interleaved) {
        if (sector % 3 == 1 && sector < 3 * s1) return 1;
        if (sector % 3 == 2 && sector < 3 * s2) return 2;
        if (sector % 3 == 0 && sector < 3 * s0) return 0;
        return 3;
    }
    if (sector < s0) return 0;
    if (sector < s0 + s1) return 1;
    if (sector < s0 + s1 + s2) return 2;
    return 3;
}
static_assert(mrope_axis(0, 11, 11, 10, 0, true) == 0 && mrope_axis(1, 11, 11, 10, 0, true) == 1 &&
              mrope_axis(2, 11, 11, 10, 0, true) == 2 && mrope_axis(29, 11, 11, 10, 0, true) == 2 &&
              mrope_axis(30, 11, 11, 10, 0, true) == 0 && mrope_axis(31, 11, 11, 10, 0, true) == 1);
static_assert(mrope_axis(10, 16, 24, 24, 0, false) == 0 && mrope_axis(16, 16, 24, 24, 0, false) == 1 &&
              mrope_axis(40, 16, 24, 24, 0, false) == 2);

// The rope layout of the text model. Usable when the sections cover every rotary pair once with t, h and w only.
struct MropeLayout {
    int s[MROPE_AXES] = {0, 0, 0, 0};
    bool interleaved = true;
    // "" when the layout fits rope_dim, else why not.
    std::string check(int rope_dim) const {
        for (int v : s)
            if (v < 0) return "negative section";
        if (s[3] != 0) return "a fourth (e) section is not supported";
        const int64_t sum = int64_t(s[0]) + int64_t(s[1]) + int64_t(s[2]) + int64_t(s[3]);
        if (sum <= 0) return "no sections";
        if (rope_dim <= 0 || rope_dim % 2 || sum != int64_t(rope_dim / 2))
            return "sections sum " + std::to_string(sum) + " != rope_dim / 2 = " + std::to_string(rope_dim / 2);
        for (int i = 0; i < rope_dim / 2; ++i)
            if (mrope_axis(i, s[0], s[1], s[2], s[3], interleaved) == 3) return "pair " + std::to_string(i) + " has no axis";
        return {};
    }
};

// A registered picture as the position planner sees it: ids [first_id, first_id + grid_t * grid_h * grid_w), one
// merged row each, in (t, h, w) raster order (Encoder::encode's merged-row order; grid_t = 1 for a still picture).
struct MropePicture {
    int32_t first_id = 0;
    int grid_t = 1, grid_h = 0, grid_w = 0;
};

// Rope positions of a sequence with pictures, HF Qwen3-VL get_rope_index rules: a text row at sequence index s rotates
// at p = s + delta on all axes; a picture run that starts at sequence index s0 has base = s0 + delta and its row
// (ti, hi, wi) rotates at (base + ti, base + hi, base + wi); the text after it continues at base + max(t, h, w extent),
// so delta += extent - rows when the run closes. A run is the longest stretch of consecutive ids of one picture; it
// may span forward chunks (closed by the next row that does not continue it). Plain host code (no SYCL).
class MropePlanner {
public:
    void reset() noexcept { *this = MropePlanner{}; }
    // No picture row seen since reset(): text rotates at its sequence index (the unchanged 1D path).
    bool idle() const noexcept { return delta_ == 0 && !run_open_; }
    int delta() const noexcept { return delta_; }
    bool run_open() const noexcept { return run_open_; }

    // For a nonempty chunk the caller already validated as all text.
    // The scalar base suffices for 1D RoPE, with no axis-major staging buffer.
    int plan_text(int seq0) noexcept {
        close();
        return seq0 + delta_;
    }

    // Plans sequence rows [seq0, seq0 + M) with token ids ids[0, M). lookup(m) returns the MropePicture of row m or
    // nullptr for a text row. pos receives the axis-major positions pos[a * M + m] (a = t, h, w, e; e = t). Returns
    // true when every row is text: those rows rotate at the contiguous 1D positions pos0 + m (pos0 = seq0 + delta).
    // scalar_delta optionally records the offset after closing any previous run at each row.
    // The 1D drafter uses that offset for image placeholders, not the picture's individual axes.
    template <class Lookup>
    bool plan(int seq0, int M, const int32_t* ids, Lookup&& lookup, std::vector<int32_t>& pos, int& pos0,
              std::vector<int32_t>* scalar_delta = nullptr) {
        if (M <= 0 || !ids) throw std::invalid_argument("qwen35 mrope: bad rows");
        pos.resize(size_t(MROPE_AXES) * size_t(M));
        if (scalar_delta) scalar_delta->resize(size_t(M));
        bool all_text = true;
        for (int m = 0; m < M; ++m) {
            const MropePicture* pic = lookup(m);
            const int s = seq0 + m;
            if (!pic) {
                close();
                const int p = s + delta_;
                if (scalar_delta) (*scalar_delta)[size_t(m)] = delta_;
                for (int a = 0; a < MROPE_AXES; ++a) pos[size_t(a) * M + size_t(m)] = p;
                continue;
            }
            all_text = false;
            const int32_t id = ids[m];
            const int64_t plane = int64_t(pic->grid_h) * pic->grid_w;
            const int64_t k = int64_t(id) - pic->first_id;
            if (pic->grid_t < 1 || pic->grid_h < 1 || pic->grid_w < 1 || k < 0 || k >= plane * pic->grid_t)
                throw std::out_of_range("qwen35 mrope: picture row outside its grid");
            if (!run_open_ || run_first_id_ != pic->first_id || id != run_next_id_) {
                close();
                run_open_ = true;
                run_first_id_ = pic->first_id;
                run_base_ = s + delta_;
                run_rows_ = 0;
                run_extent_ = 0;
            }
            if (scalar_delta) (*scalar_delta)[size_t(m)] = delta_;
            const int ti = int(k / plane), hi = int((k % plane) / pic->grid_w), wi = int(k % pic->grid_w);
            pos[size_t(0) * M + size_t(m)] = run_base_ + ti;
            pos[size_t(1) * M + size_t(m)] = run_base_ + hi;
            pos[size_t(2) * M + size_t(m)] = run_base_ + wi;
            pos[size_t(3) * M + size_t(m)] = run_base_ + ti;
            run_extent_ = std::max({run_extent_, ti + 1, hi + 1, wi + 1});
            ++run_rows_;
            run_next_id_ = id + 1;
        }
        pos0 = seq0 + delta_;
        return all_text;
    }

private:
    void close() noexcept {
        if (!run_open_) return;
        delta_ += run_extent_ - run_rows_;
        run_open_ = false;
    }
    int delta_ = 0;            // rope position - sequence index for the text after every closed run
    bool run_open_ = false;
    int32_t run_first_id_ = 0, run_next_id_ = 0;
    int run_base_ = 0, run_rows_ = 0, run_extent_ = 0;
};

namespace detail {
// NeoX-pair M-RoPE in place on buf [M][n_heads][head_dim] (first rope_dim dims rotated), axis-major positions
// pos [4][M]. Same frequency and rotation arithmetic as xe2_ops launch_rope (neox, no rope factors), so a row with
// equal axes is the 1D result.
template <bool Interleaved>
struct MRope : Props {
    float* buf;
    const int32_t* pos;
    int M, n_heads, head_dim, rope_dim, s0, s1, s2, s3;
    float theta;
    void operator()(sycl::nd_item<1> it) const {
        const int half = rope_dim / 2;
        const int total = M * n_heads * half;
        const int g = static_cast<int>(it.get_global_id(0));
        if (g >= total) return;
        const int i = g % half;
        const int tmp = g / half;
        const int h = tmp % n_heads;
        const int m = tmp / n_heads;
        const int axis = mrope_axis(i, s0, s1, s2, s3, Interleaved);
        const int p = pos[axis * M + m];
        const float freq = sycl::pow(theta, -2.0f * static_cast<float>(i) / static_cast<float>(rope_dim));
        const float angle = static_cast<float>(p) * freq;
        const float c = sycl::cos(angle);
        const float s = sycl::sin(angle);
        float* row = buf + (static_cast<size_t>(m) * n_heads + h) * head_dim;
        const float x0 = row[i], x1 = row[i + half];
        row[i] = x0 * c - x1 * s;
        row[i + half] = x0 * s + x1 * c;
    }
};
}  // namespace detail

// d_pos: device [4][M] from MropePlanner::plan, already copied (in-order queue: the copy runs first).
inline void launch_mrope(sycl::queue& q, float* buf, const int32_t* d_pos, int M, int n_heads, int head_dim,
                         int rope_dim, float theta, const MropeLayout& lay) {
    if (!q.is_in_order()) throw std::invalid_argument("qwen35 mrope: queue must be in-order");
    if (M <= 0 || n_heads <= 0 || rope_dim <= 0 || rope_dim % 2 || rope_dim > head_dim)
        throw std::invalid_argument("qwen35 mrope: bad shape");
    if (auto err = lay.check(rope_dim); !err.empty())
        throw std::invalid_argument("qwen35 mrope: invalid layout (" + err + ")");
    const size_t items = size_t(M) * size_t(n_heads) * size_t(rope_dim / 2);
    if (lay.interleaved)
        q.parallel_for(detail::flat_range(items), detail::MRope<true>{{}, buf, d_pos, M, n_heads, head_dim, rope_dim,
                                                                       lay.s[0], lay.s[1], lay.s[2], lay.s[3], theta});
    else
        q.parallel_for(detail::flat_range(items), detail::MRope<false>{{}, buf, d_pos, M, n_heads, head_dim, rope_dim,
                                                                        lay.s[0], lay.s[1], lay.s[2], lay.s[3], theta});
}

#endif  // B70_QWEN35_VISION_CPU_ONLY

}  // namespace b70::q35_vision
