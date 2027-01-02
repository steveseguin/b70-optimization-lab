#include "arcane_hybrid_runtime.hpp"
#include "ikc_q4_k_common.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <dlfcn.h>
#include <stdexcept>
#include <utility>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <locale>
#include <numeric>
#include <sstream>
#include <vector>
#include <array>

namespace {
using namespace arcane::hybrid;
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed " #expr); } while (false)

constexpr uint32_t layers = 8, context = 256;
constexpr uint32_t manifest_magic = 0x4D434B49u;
constexpr uint32_t q4k_seed = 0x51A7u;
using Matrix = std::vector<float>;
using WaitTime = uint64_t (*)(ArcEvent);
using Snapshots = std::vector<std::vector<uint8_t>>;

struct Manifest {
    uint32_t struct_size;
    uint32_t magic;
    uint32_t seed;
    uint32_t reserved;
};

Manifest q4k_manifest() { return {16, manifest_magic, q4k_seed, ARCANE_IKC_LAYOUT_Q4_K_PACKED}; }

ModelProfile model_q4k(uint32_t H) {
    ModelProfile profile;
    profile.hidden_size = H;
    profile.default_ctx_tokens = context;
    for (uint32_t i = 0; i < layers; ++i) {
        LayerProfile layer;
        layer.layer_idx = i;
        layer.weight_bytes = (uint64_t)H * (H / IKC_Q4_K_BLOCK_ELEMS) * IKC_Q4_K_BLOCK_BYTES;
        layer.kv_bytes_per_token = (i < 5 ? 4 : 12) * 64 * 4;
        profile.layers.push_back(layer);
    }
    return profile;
}

ModelProfile model_q8(uint32_t H) {
    ModelProfile profile = model_q4k(H);
    for (auto& layer : profile.layers) layer.weight_bytes = (uint64_t)H * H / 32 * 34;
    return profile;
}

// Build one row of H columns of raw 144-byte Q4_K super-blocks and dequantize
// independently in FP64 for the golden oracle.
double q4k_weight_fp64(const uint8_t* blk144, uint32_t col) {
    const uint16_t dh = (uint16_t)((uint16_t)blk144[0] | ((uint16_t)blk144[1] << 8));
    const uint16_t mh = (uint16_t)((uint16_t)blk144[2] | ((uint16_t)blk144[3] << 8));
    const double d = (double)ikc_q4_k_fp16_to_fp32(dh);
    const double dmin = (double)ikc_q4_k_fp16_to_fp32(mh);
    uint32_t scale = 0, min = 0;
    const uint32_t g = col / 32u, l = col % 32u;
    ikc_q4_k_get_scale_min(blk144 + 4, g, &scale, &min);
    const uint32_t q = ((uint32_t)blk144[16u + (g / 2u) * 32u + l] >> (4u * (g & 1u))) & 15u;
    return ((d * (double)scale) * (double)q) - ((dmin * (double)min));
}

std::vector<double> oracle_q4k(const Matrix& input, uint32_t H, uint32_t M, uint32_t seed) {
    std::vector<double> x(input.begin(), input.end()), y(input.size());
    const size_t row_bytes = (size_t)(H / IKC_Q4_K_BLOCK_ELEMS) * IKC_Q4_K_BLOCK_BYTES;
    std::vector<uint8_t> layer_bytes((size_t)H * row_bytes);
    for (uint32_t l = 0; l < layers; ++l) {
        for (uint32_t n = 0; n < H; ++n) {
            const int ok = ikc_q4_k_fill_layer(layer_bytes.data() + (size_t)n * row_bytes,
                                               l, H, seed ^ (n * 0x85EBCA6Bu));
            CHECK(ok == 1);
        }
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < H; ++n) {
                const uint8_t* row_w = layer_bytes.data() + (size_t)n * row_bytes;
                double sum = 0.0;
                for (uint32_t k = 0; k < H; ++k) {
                    const uint8_t* blk = row_w + (size_t)(k / IKC_Q4_K_BLOCK_ELEMS) * IKC_Q4_K_BLOCK_BYTES;
                    const double w = q4k_weight_fp64(blk, k % IKC_Q4_K_BLOCK_ELEMS);
                    sum += w * x[m * H + k];
                }
                y[m * H + n] = sum;
            }
        }
        x.swap(y);
    }
    return x;
}

// Exact power-of-two input factor keeping final 8-layer activations ~O(1).
float q4k_input_scale(uint32_t H) { return std::ldexp(1.0f, H <= 256u ? -27 : -35); }

Matrix inputs_q4k(uint32_t H, uint32_t M) {
    Matrix x((size_t)H * M);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = q4k_input_scale(H) * static_cast<float>(std::sin(i * 0.17) + 0.25 * std::cos(i * 0.023));
    return x;
}

Matrix inputs_q8(uint32_t H, uint32_t M) {
    Matrix x((size_t)H * M);
    for (size_t i = 0; i < x.size(); ++i)
        x[i] = static_cast<float>(std::sin(i * 0.17) + 0.25 * std::cos(i * 0.023));
    return x;
}

// Standalone IEEE-754 binary16 -> binary32 decode for the golden block oracle,
// written without calling any ikc_q4_k_* helper.
float golden_fp16_to_fp32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t bits = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            bits = sign;
        } else {
            uint32_t e = 113u;
            while ((mant & 0x400u) == 0u) { mant <<= 1; --e; }
            bits = sign | (e << 23) | ((mant & 0x3FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (mant << 13) | (mant ? 0x00400000u : 0u);
    } else {
        bits = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, sizeof(out));
    return out;
}

// Hand-coded 144-byte GGML block_q4_K golden fixture with normal positive FP16
// d = 0x3B20 (0.890625) and dmin = 0x2F40 (0.11328125), group scales
// s = {17, 29, 42, 63, 33, 50, 19, 60} and mins m = {11, 27, 38, 55, 45, 12, 58, 23}
// packed into scales[12] (non-zero high 2 bits in sc[0..7] exercise the masks for
// g < 4 and the <<4 shifts for g >= 4), plus mixed low/high nibbles in qs[128].
bool run_golden_q4k_block_test() {
    const uint8_t blk[IKC_Q4_K_BLOCK_BYTES] = {
        0x20, 0x3b, 0x40, 0x2f, 0x91, 0xdd, 0x6a, 0xff, 0x8b, 0x1b, 0xe6, 0x77, 0xd1, 0xc2, 0xa3, 0x7c,
        0x50, 0xc7, 0x4f, 0xb6, 0x3e, 0xa5, 0x2d, 0x94, 0x1c, 0x83, 0x0b, 0x72, 0xfa, 0x61, 0xe9, 0x50,
        0xd8, 0x4f, 0xc7, 0x3e, 0xb6, 0x2d, 0xa5, 0x1c, 0x94, 0x0b, 0x83, 0xfa, 0x72, 0xe9, 0x61, 0xd8,
        0xfa, 0x61, 0xe9, 0x50, 0xd8, 0x4f, 0xc7, 0x3e, 0xb6, 0x2d, 0xa5, 0x1c, 0x94, 0x0b, 0x83, 0xfa,
        0x72, 0xe9, 0x61, 0x08, 0x50, 0xc7, 0x4f, 0xb6, 0x3e, 0xa5, 0x2d, 0x94, 0x1c, 0x83, 0x0b, 0x72,
        0x94, 0x0b, 0x83, 0xfa, 0x72, 0xef, 0x61, 0xd8, 0x50, 0xc7, 0x4f, 0xb6, 0x3e, 0xa5, 0x2d, 0x94,
        0x1c, 0x83, 0x0b, 0x72, 0xfa, 0x61, 0xe9, 0x50, 0xd8, 0x4f, 0xc7, 0x3e, 0xb6, 0x2d, 0xa5, 0x1c,
        0x3e, 0xa5, 0x2d, 0x94, 0x1c, 0x83, 0x0b, 0x72, 0xfa, 0x61, 0xe9, 0x50, 0xd8, 0x4f, 0xc7, 0x3e,
        0xb6, 0x2d, 0xa5, 0x1c, 0x94, 0x0b, 0x83, 0xfa, 0x72, 0xe9, 0x61, 0xd8, 0x50, 0xc7, 0x4f, 0xf6,
    };
    static_assert(sizeof(blk) == 144, "block_q4_K must be 144 bytes");
    const uint8_t* const sc = blk + 4;
    const uint8_t* const qs = blk + 16;
    const float d = golden_fp16_to_fp32((uint16_t)((uint16_t)blk[0] | ((uint16_t)blk[1] << 8)));
    const float dmin = golden_fp16_to_fp32((uint16_t)((uint16_t)blk[2] | ((uint16_t)blk[3] << 8)));
    if (d != 0.890625f || dmin != 0.11328125f) return false;

    // Independent inline GGML decode for all 256 elements (no ikc_q4_k_* calls).
    for (uint32_t col = 0; col < IKC_Q4_K_BLOCK_ELEMS; ++col) {
        const uint32_t g = col / 32u, l = col % 32u;
        uint32_t scale = 0, min = 0;
        if (g < 4u) {
            scale = sc[g] & 63u;
            min = sc[g + 4u] & 63u;
        } else {
            scale = (sc[g + 4u] & 15u) | ((sc[g - 4u] >> 6) << 4);
            min = (sc[g + 4u] >> 4) | ((sc[g] >> 6) << 4);
        }
        const uint32_t q = ((uint32_t)qs[(g / 2u) * 32u + l] >> (4u * (g & 1u))) & 15u;
        const float expected = (d * static_cast<float>(scale)) * static_cast<float>(q) -
                               (dmin * static_cast<float>(min));
        const float actual = ikc_q4_k_dequant_elem(blk, col);
        if (!std::isfinite(actual) ||
            std::abs(actual - expected) > 1e-6f * std::max(1.0f, std::abs(expected)))
            return false;
    }

    // Exact precomputed golden spot checks spanning both scale/min encodings.
    struct GoldenPoint { uint32_t col; float want; };
    static constexpr GoldenPoint points[] = {
        {0, -1.24609375f}, {17, 225.86328125f}, {32, 126.08203125f},
        {100, 723.19140625f}, {128, 112.46484375f}, {159, 347.58984375f},
        {200, 162.6484375f}, {255, 798.95703125f},
    };
    for (const auto& p : points)
        if (ikc_q4_k_dequant_elem(blk, p.col) != p.want) return false;
    return true;
}

struct Error {
    double relative_L2 = 0, max_abs_err = 0;
    bool pass() const { return relative_L2 <= 1e-4 && max_abs_err <= 1e-3; }
};

template<class T>
Error compare(const Matrix& actual, const std::vector<T>& reference) {
    CHECK(actual.size() == reference.size());
    double max_abs = 0, diff2 = 0, norm2 = 0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double expected = reference[i];
        const double delta = actual[i] - expected;
        CHECK(std::isfinite(delta));
        max_abs = std::max(max_abs, std::abs(delta));
        diff2 += delta * delta;
        norm2 += expected * expected;
    }
    CHECK(norm2 > 0 && std::isfinite(norm2) && std::isfinite(diff2));
    return {std::sqrt(diff2 / norm2), max_abs};
}

// Independent [0,8) CPU stage_forward run without planner, ring or executor.
struct CpuResources {
    const ArcBackendV1& v;
    ArcDevice dev{};
    ArcStream stream{};
    ArcEvent event{};
    ArcBuffer buf{};
    ArcKvPool pool{};
    ArcStage stage{};

    explicit CpuResources(const ArcBackendV1& api) : v(api) {}
    CpuResources(const CpuResources&) = delete;
    CpuResources& operator=(const CpuResources&) = delete;
    ~CpuResources() { release(); }

    bool release() {
        bool ok = true;
        if (stage && v.stage_close(std::exchange(stage, 0)) != ARC_OK) ok = false;
        if (pool && ok && v.kv_pool_destroy(std::exchange(pool, 0)) != ARC_OK) ok = false;
        if (buf && v.free(dev, std::exchange(buf, 0)) != ARC_OK) ok = false;
        if (event && v.event_destroy(std::exchange(event, 0)) != ARC_OK) ok = false;
        if (stream && v.stream_destroy(std::exchange(stream, 0)) != ARC_OK) ok = false;
        if (ok && dev && v.close(std::exchange(dev, 0)) != ARC_OK) ok = false;
        return ok;
    }
};

Matrix monolithic(const ArcBackendV1& v, const Matrix& input, uint32_t H, uint32_t M,
                  const void* manifest, uint64_t manifest_bytes) {
    Matrix result(input.size());
    const size_t bytes = input.size() * sizeof(float);
    CpuResources r(v);
    CHECK(v.open(0, &r.dev) == ARC_OK);
    CHECK(v.stream_create(r.dev, &r.stream) == ARC_OK);
    CHECK(v.event_create(r.dev, &r.event) == ARC_OK);
    CHECK(v.alloc(r.dev, bytes, 64, &r.buf) == ARC_OK);
    ArcStageDesc d{};
    d.struct_size = sizeof(d);
    d.model_family = 0x494b43;
    d.layer_end = layers;
    d.hidden = H;
    d.max_rows = M;
    d.kv_tokens = context;
    d.slots = 1;
    d.kv_heads = 4;
    d.head_dim = 64;
    d.kv_dtype = ARC_DT_BF16;
    d.wire_dtype = ARC_DT_FP32;
    d.weight_manifest = manifest;
    d.weight_manifest_bytes = manifest_bytes;
    CHECK(v.kv_pool_create(r.dev, &d, &r.pool) == ARC_OK);
    ArcStageOpen args{};
    args.struct_size = sizeof(args);
    args.desc = &d;
    args.kv_pool = r.pool;
    CHECK(v.stage_open(r.dev, &args, &r.stage) == ARC_OK);
    CHECK(v.h2d_async(r.stream, r.buf, input.data(), bytes, r.event) == ARC_OK);
    CHECK(v.event_wait(r.event, UINT64_MAX) == ARC_OK);
    CHECK(v.stage_forward(r.stage, r.buf, M, 0, 0, r.stream, r.event) == ARC_OK);
    CHECK(v.event_wait(r.event, UINT64_MAX) == ARC_OK);
    CHECK(v.d2h_async(r.stream, result.data(), r.buf, bytes, r.event) == ARC_OK);
    CHECK(v.event_wait(r.event, UINT64_MAX) == ARC_OK);
    CHECK(r.release());
    return result;
}

// Verify pinned host range boundaries (exact [base, end) valid, overhang and
// straddling ranges rejected) on multiple pins including nearby/adjacent pins.
// Only in-bounds host bytes are touched on ARC_OK paths, so this is ASan-clean.
bool check_adjacent_pin_boundary(const ArcBackendV1& v) {
    constexpr size_t pin_bytes = 256;
    constexpr size_t count = 8;
    ArcDevice dev{};
    ArcStream stream{};
    ArcEvent event{};
    ArcBuffer buf{};
    std::vector<void*> pins(count, nullptr);
    bool ok = true;

    auto cleanup = [&]() {
        if (buf && v.free(dev, buf) != ARC_OK) ok = false;
        for (size_t i = 0; i < count; ++i)
            if (pins[i] && v.host_pin_free(dev, pins[i]) != ARC_OK) ok = false;
        if (event && v.event_destroy(event) != ARC_OK) ok = false;
        if (stream && v.stream_destroy(stream) != ARC_OK) ok = false;
        if (dev && v.close(dev) != ARC_OK) ok = false;
        return ok;
    };

    if (v.open(0, &dev) != ARC_OK || v.stream_create(dev, &stream) != ARC_OK ||
        v.event_create(dev, &event) != ARC_OK ||
        v.alloc(dev, 4096, 64, &buf) != ARC_OK) ok = false;
    for (size_t i = 0; i < count && ok; ++i) {
        if (v.host_pin_alloc(dev, pin_bytes, &pins[i]) != ARC_OK || !pins[i]) ok = false;
    }
    for (size_t i = 0; i < count && ok; ++i) {
        char* base = (char*)pins[i];
        // Exact full pin [base, end) and exact tail [end - 16, end) are valid.
        ok = ok && v.d2h_async(stream, base, buf, pin_bytes, event) == ARC_OK;
        if (ok) ok = v.event_wait(event, UINT64_MAX) == ARC_OK;
        ok = ok && v.d2h_async(stream, base + pin_bytes - 16, buf, 16, event) == ARC_OK;
        if (ok) ok = v.event_wait(event, UINT64_MAX) == ARC_OK;
        // Overhangs past end (or straddling into a neighbor) are rejected without DMA.
        ok = ok && v.d2h_async(stream, base, buf, pin_bytes + 1, event) == ARC_INVALID;
        ok = ok && v.d2h_async(stream, base + 1, buf, pin_bytes, event) == ARC_INVALID;
        ok = ok && v.d2h_async(stream, base + pin_bytes - 8, buf, 16, event) == ARC_INVALID;
        // Partial overlap starting before base is also rejected (if any neighbor precedes it).
        ok = ok && v.h2d_async(stream, buf, base + pin_bytes - 8, 16, event) == ARC_INVALID;

        // Manifest exactly fitting at [end - 16, end) is accepted; straddling end is rejected.
        Manifest m = q4k_manifest();
        std::memcpy(base + pin_bytes - 16, &m, sizeof(m));
        ArcStageDesc d{};
        d.struct_size = sizeof(d);
        d.model_family = 0x494b43;
        d.layer_begin = 0;
        d.layer_end = 2;
        d.hidden = 256;
        d.max_rows = 8;
        d.kv_tokens = context;
        d.slots = 1;
        d.kv_heads = 4;
        d.head_dim = 64;
        d.kv_dtype = ARC_DT_BF16;
        d.wire_dtype = ARC_DT_FP32;
        d.weight_manifest = base + pin_bytes - 16;
        d.weight_manifest_bytes = sizeof(m);
        ArcKvPool pool = 0;
        ok = ok && v.kv_pool_create(dev, &d, &pool) == ARC_OK && pool != 0;
        if (pool) ok = ok && v.kv_pool_destroy(pool) == ARC_OK;

        d.weight_manifest = base + pin_bytes - 8; // 8 bytes short of end -> straddles end
        pool = 0;
        ok = ok && v.kv_pool_create(dev, &d, &pool) == ARC_INVALID && pool == 0;
    }
    return cleanup() && ok;
}

// Unmatched dangling endpoint pin + bytes must be rejected with ARC_INVALID by
// at_pin_end deferral in valid_host_range (half-open [base, end) pins), while an
// interior range in the same pin remains accepted.
bool check_unmatched_pin_endpoint(const ArcBackendV1& v) {
    constexpr size_t pin_bytes = 256;
    ArcDevice dev{};
    ArcStream stream{};
    ArcEvent event{};
    ArcBuffer buf{};
    void* pin = nullptr;
    bool ok = true;

    auto cleanup = [&]() {
        if (pin && v.host_pin_free(dev, pin) != ARC_OK) ok = false;
        if (buf && v.free(dev, buf) != ARC_OK) ok = false;
        if (event && v.event_destroy(event) != ARC_OK) ok = false;
        if (stream && v.stream_destroy(stream) != ARC_OK) ok = false;
        if (dev && v.close(dev) != ARC_OK) ok = false;
        return ok;
    };

    if (v.open(0, &dev) != ARC_OK || v.stream_create(dev, &stream) != ARC_OK ||
        v.event_create(dev, &event) != ARC_OK ||
        v.alloc(dev, 4096, 64, &buf) != ARC_OK ||
        v.host_pin_alloc(dev, pin_bytes, &pin) != ARC_OK || !pin) ok = false;
    if (ok) {
        uint8_t* const end = (uint8_t*)pin + pin_bytes;
        if (v.d2h_async(stream, end, buf, 16, event) != ARC_INVALID) ok = false;
        if (v.d2h_async(stream, end, buf, pin_bytes, event) != ARC_INVALID) ok = false;
        if (v.h2d_async(stream, buf, end, 16, event) != ARC_INVALID) ok = false;
        if (ok) ok = v.d2h_async(stream, (uint8_t*)pin, buf, 16, event) == ARC_OK;
        if (ok) ok = v.event_wait(event, UINT64_MAX) == ARC_OK;
    }
    return cleanup() && ok;
}

bool run_negative_checks(const ArcBackendV1& v, bool with_pin_check) {
    bool ok = true;
    const uint64_t q4_bit = ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q4_K_PACKED);
    const uint64_t q8_bit = ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q8_0_PLANAR_V0);
    uint64_t mask = 0;
    uint32_t mbytes = sizeof(mask);
    ArcDevice dev{};
    if (v.open(0, &dev) != ARC_OK) return false;
    if (v.query_capabilities(dev, "supported_layouts_mask", &mask, &mbytes) != ARC_OK ||
        mbytes != sizeof(mask) || (mask & q4_bit) == 0 || (mask & q8_bit) == 0) ok = false;

    Manifest q4 = q4k_manifest();
    Manifest bad_res{16, manifest_magic, 0, 99};
    Manifest q8_res{16, manifest_magic, 0, 0};
    Manifest bad_magic{16, 0x12345678u, 0, 3};
    Manifest bad_size{12, manifest_magic, 0, 3};

    auto desc_for = [](uint32_t H) {
        ArcStageDesc d{};
        d.struct_size = sizeof(d);
        d.model_family = 0x494b43;
        d.layer_begin = 0;
        d.layer_end = 2;
        d.hidden = H;
        d.max_rows = 8;
        d.kv_tokens = context;
        d.slots = 1;
        d.kv_heads = 4;
        d.head_dim = 64;
        d.kv_dtype = ARC_DT_BF16;
        d.wire_dtype = ARC_DT_FP32;
        return d;
    };

    // 1. Q4_K with hidden = 128 must be rejected by kv_pool_create.
    {
        ArcStageDesc d = desc_for(128);
        d.weight_manifest = &q4;
        d.weight_manifest_bytes = sizeof(q4);
        ArcKvPool pool = 0;
        ok = ok && v.kv_pool_create(dev, &d, &pool) == ARC_INVALID && pool == 0;
    }
    // 2. Unknown reserved = 99, bad magic, bad struct_size must be rejected.
    {
        ArcStageDesc d = desc_for(256);
        for (const Manifest* m : {&bad_res, &bad_magic, &bad_size}) {
            d.weight_manifest = m;
            d.weight_manifest_bytes = sizeof(*m);
            ArcKvPool pool = 0;
            ok = ok && v.kv_pool_create(dev, &d, &pool) == ARC_INVALID && pool == 0;
        }
        // Unknown reserved in stage_open must also be rejected.
        q4.reserved = 3;
        ArcKvPool pool = 0;
        d.weight_manifest = &q4;
        d.weight_manifest_bytes = sizeof(q4);
        if (v.kv_pool_create(dev, &d, &pool) == ARC_OK && pool) {
            ArcStageDesc sd = d;
            sd.weight_manifest = &bad_res;
            sd.weight_manifest_bytes = sizeof(bad_res);
            ArcStageOpen so{};
            so.struct_size = sizeof(so);
            so.kv_pool = pool;
            so.desc = &sd;
            ArcStage stage = 0;
            ok = ok && v.stage_open(dev, &so, &stage) == ARC_INVALID && stage == 0;
            ok = ok && v.kv_pool_destroy(pool) == ARC_OK;
        } else ok = false;
    }
    // 3. Mismatched pool->layout != stage->layout (both seed 0 so only layout differs).
    {
        Manifest q4_zero{16, manifest_magic, 0, ARCANE_IKC_LAYOUT_Q4_K_PACKED};
        ArcStageDesc d = desc_for(256);
        d.weight_manifest = &q4_zero;
        d.weight_manifest_bytes = sizeof(q4_zero);
        ArcKvPool q4_pool = 0;
        if (v.kv_pool_create(dev, &d, &q4_pool) == ARC_OK && q4_pool) {
            ArcStageOpen so{};
            so.struct_size = sizeof(so);
            so.kv_pool = q4_pool;
            ArcStage stage = 0;

            ArcStageDesc sd = d;
            sd.weight_manifest = &q8_res; // layout 1, seed 0 (pool has layout 3, seed 0)
            sd.weight_manifest_bytes = sizeof(q8_res);
            so.desc = &sd;
            ok = ok && v.stage_open(dev, &so, &stage) == ARC_INVALID && stage == 0;

            sd.weight_manifest = nullptr;
            sd.weight_manifest_bytes = 0; // NULL manifest -> layout 1, seed 0
            ok = ok && v.stage_open(dev, &so, &stage) == ARC_INVALID && stage == 0;

            // Matching Q4_K layout opens cleanly, then close it.
            sd = d;
            so.desc = &sd;
            ok = ok && v.stage_open(dev, &so, &stage) == ARC_OK && stage != 0;
            ok = ok && v.stage_close(stage) == ARC_OK;
            ok = ok && v.kv_pool_destroy(q4_pool) == ARC_OK;
        } else ok = false;

        // Reverse direction: q8_0 pool (NULL manifest, seed 0) with Q4_K stage (seed 0).
        d.weight_manifest = nullptr;
        d.weight_manifest_bytes = 0;
        ArcKvPool q8_pool = 0;
        if (v.kv_pool_create(dev, &d, &q8_pool) == ARC_OK && q8_pool) {
            ArcStageDesc sd = d;
            sd.weight_manifest = &q4_zero;
            sd.weight_manifest_bytes = sizeof(q4_zero);
            ArcStageOpen so{};
            so.struct_size = sizeof(so);
            so.kv_pool = q8_pool;
            so.desc = &sd;
            ArcStage stage = 0;
            ok = ok && v.stage_open(dev, &so, &stage) == ARC_INVALID && stage == 0;
            ok = ok && v.kv_pool_destroy(q8_pool) == ARC_OK;
        } else ok = false;
    }
    if (v.close(dev) != ARC_OK) ok = false;
    if (with_pin_check && !check_adjacent_pin_boundary(v)) ok = false;
    return ok;
}

constexpr size_t warmups = 2, iterations = 10;
constexpr const char* metrics[] = {"stage0_gpu_ms", "boundary_ring_ms", "stage1_cpu_ms", "total_ms"};

struct Timing {
    double median = 0, mean = 0;
};

struct Result {
    uint32_t H, M;
    Error fp64{}, fp32{};
    std::array<Timing, 4> timings{};
    bool planned = false, compared = false, timed = false, exact = false;
    bool snapshots = false, cancelled = false, released = false;

    bool pass() const {
        return planned && compared && fp64.pass() && fp32.pass() && timed && exact &&
               snapshots && cancelled && released;
    }
};

uint64_t now_ns() {
    timespec ts{};
    CHECK(clock_gettime(CLOCK_MONOTONIC, &ts) == 0);
    return uint64_t(ts.tv_sec) * 1000000000 + ts.tv_nsec;
}

void run_case(PluginRegistry& registry, WaitTime wait_ns, Result& result) {
    const uint32_t H = result.H, M = result.M;
    auto input = inputs_q4k(H, M);
    const Manifest manifest = q4k_manifest();
    const auto golden = oracle_q4k(input, H, M, manifest.seed);
    const auto cpu = monolithic(*registry.table(1), input, H, M, &manifest, sizeof(manifest));
    Matrix output(input.size());
    const size_t bytes = input.size() * sizeof(float);
    arcane_activation_desc_t in{input.data(), bytes, M, H}, out{output.data(), bytes, M, H};

    // Unaligned manifest wire bytes exercise memcpy-based reading at pool and stage open.
    alignas(uint32_t) uint8_t wire[sizeof(manifest) + 1]{};
    std::memcpy(wire + 1, &manifest, sizeof(manifest));
    PlannerConfig cfg;
    cfg.allow_fewer_stages = false;
    cfg.activation_elem_bytes = sizeof(float);
    std::string error;
    std::atomic<bool> cancel{false};
    uint64_t gpu_end = 0;
    HybridPipelineExecutor exec;
    CHECK(exec.initialize(registry, model_q4k(H), cfg, [&](size_t i, const StagePlan&, ArcStageDesc& d) {
        if (i == 1) d.kv_heads = 12;
        d.weight_manifest = wire + 1;
        d.weight_manifest_bytes = sizeof(manifest);
    }, &error));
    const auto& plan = exec.plan_result().stages;
    CHECK(plan.size() == 2 && plan[0].device_idx == 0 && plan[1].device_idx == 1);
    CHECK(plan[0].vendor == ARCANE_VENDOR_INTEL_L0 && plan[1].vendor == ARCANE_VENDOR_MOCK);
    CHECK(plan[0].layer_begin == 0 && plan[0].layer_end == 5);
    CHECK(plan[1].layer_begin == 5 && plan[1].layer_end == layers);
    CHECK(plan[0].boundary_activation_bytes_per_tok == H * sizeof(float));
    CHECK(exec.boundary_ring_count() == 1);
    const auto& ring = *exec.boundary_ring(0);
    CHECK(ring.uses_plugin_pinned_memory() && ring.slot_data(0) != ring.slot_data(1));
    result.planned = true;

    auto bad = in;
    bad.row_stride_bytes = H * sizeof(float) - 1;
    CHECK(exec.run_forward(bad, out) == ARC_INVALID && !exec.completed_stages());
    bad = in;
    bad.dtype = ARC_DT_FP16;
    CHECK(exec.run_forward(bad, out) == ARC_INVALID && !exec.completed_stages());

    exec.set_progress_callback([&](size_t i) { if (!i) gpu_end = now_ns(); });
    std::array<std::array<double, iterations>, 4> samples{};
    for (size_t i = 0; i < warmups + iterations; ++i) {
        const auto start = now_ns();
        const auto status = exec.run_forward(in, out);
        const auto end = now_ns();
        CHECK(status == ARC_OK && exec.completed_stages() == 2);
        const auto slot = ring.slot_for_sequence(i + 1);
        CHECK(!ring.occupied(slot) && ring.sequence(slot) == i + 1 && ring.size_bytes(slot) == bytes);
        const auto ring_end = wait_ns(ring.producer_event(slot));
        CHECK(start <= gpu_end && gpu_end <= ring_end && ring_end <= end);
        if (i >= warmups) {
            const auto n = i - warmups;
            samples[0][n] = (gpu_end - start) / 1e6;
            samples[1][n] = (ring_end - gpu_end) / 1e6;
            samples[2][n] = (end - ring_end) / 1e6;
            samples[3][n] = (end - start) / 1e6;
        }
        result.fp64 = compare(output, golden);
        result.fp32 = compare(output, cpu);
        result.exact = std::memcmp(output.data(), cpu.data(), bytes) == 0;
        result.compared = true;
        CHECK(result.fp64.pass() && result.fp32.pass() && result.exact);
    }
    std::printf("Q4_K H=%u M=%u layers=5+3 FP64 relative_L2=%.9g max_abs_err=%.9g FP32 byte-exact\n",
                H, M, result.fp64.relative_L2, result.fp64.max_abs_err);
    for (size_t i = 0; i < samples.size(); ++i) {
        auto& s = samples[i];
        std::sort(s.begin(), s.end());
        auto& t = result.timings[i];
        t.median = (s[iterations / 2 - 1] + s[iterations / 2]) / 2;
        t.mean = std::accumulate(s.begin(), s.end(), 0.0) / iterations;
        CHECK(std::isfinite(t.median) && std::isfinite(t.mean));
        std::printf("  %s median=%.6f mean=%.6f\n", metrics[i], t.median, t.mean);
    }
    result.timed = true;
    exec.set_progress_callback({});

    Snapshots saved, changed, restored;
    CHECK(exec.save_kv_snapshots(saved) == ARC_OK && saved.size() == 2);
    CHECK(saved[0].size() == 5 * context * 1024 && saved[1].size() == 3 * context * 3072);
    exec.set_kv_position(context - M);
    CHECK(exec.run_forward(in, out) == ARC_OK);
    CHECK(exec.save_kv_snapshots(changed) == ARC_OK && changed.size() == 2);
    CHECK(changed[0] != saved[0] && changed[1] != saved[1]);
    auto truncated = saved;
    truncated.back().pop_back();
    CHECK(exec.restore_kv_snapshots(truncated) == ARC_INVALID && exec.last_failed_stage() == 1);
    CHECK(exec.save_kv_snapshots(restored) == ARC_OK && restored == changed);
    CHECK(exec.restore_kv_snapshots(saved) == ARC_OK);
    CHECK(exec.save_kv_snapshots(restored) == ARC_OK && restored == saved);
    result.snapshots = true;

    exec.set_progress_callback([&](size_t i) {
        if (i == 0) cancel.store(true, std::memory_order_release);
    });
    std::fill(output.begin(), output.end(), -99.0f);
    CHECK(exec.run_forward(in, out, &cancel) == ARC_TIMEOUT && cancel.load());
    CHECK(exec.completed_stages() == 1 && exec.last_failed_stage() == 0);
    CHECK(exec.last_error().find("cancelled") != std::string::npos);
    CHECK(std::all_of(output.begin(), output.end(), [](float x) { return x == -99; }));
    CHECK(!ring.occupied(0) && !ring.occupied(1));
    CHECK(exec.save_kv_snapshots(restored) == ARC_INVALID && restored.empty());
    CHECK(exec.restore_kv_snapshots(saved) == ARC_OK);
    CHECK(exec.save_kv_snapshots(restored) == ARC_OK && restored == saved);
    exec.set_progress_callback({});
    cancel.store(false);
    CHECK(exec.run_forward(in, out, &cancel) == ARC_OK);
    CHECK(!std::memcmp(output.data(), cpu.data(), bytes));
    CHECK(exec.save_kv_snapshots(restored) == ARC_OK && restored == changed);
    result.cancelled = true;
    exec.teardown();
    CHECK(exec.last_status() == ARC_OK && !exec.stage_count() && !exec.boundary_ring_count());
    result.released = true;
}

bool run_q8_compat(PluginRegistry& registry) {
    const uint32_t H = 128, M = 2;
    try {
        auto input = inputs_q8(H, M);
        const auto cpu = monolithic(*registry.table(1), input, H, M, nullptr, 0);
        Matrix output(input.size());
        const size_t bytes = input.size() * sizeof(float);
        arcane_activation_desc_t in{input.data(), bytes, M, H}, out{output.data(), bytes, M, H};
        PlannerConfig cfg;
        cfg.allow_fewer_stages = false;
        cfg.activation_elem_bytes = sizeof(float);
        HybridPipelineExecutor exec;
        if (!exec.initialize(registry, model_q8(H), cfg, [](size_t i, const StagePlan&, ArcStageDesc& d) {
                if (i == 1) d.kv_heads = 12;
                d.weight_manifest = nullptr;
                d.weight_manifest_bytes = 0;
            })) return false;
        const auto& plan = exec.plan_result().stages;
        if (plan.size() != 2 || plan[0].layer_begin != 0 || plan[0].layer_end != 5 ||
            plan[1].layer_begin != 5 || plan[1].layer_end != layers ||
            exec.boundary_ring_count() != 1) {
            exec.teardown();
            return false;
        }
        for (size_t i = 0; i < warmups + 3; ++i) {
            if (exec.run_forward(in, out) != ARC_OK || exec.completed_stages() != 2 ||
                std::memcmp(output.data(), cpu.data(), bytes) != 0) {
                exec.teardown();
                return false;
            }
        }
        exec.teardown();
        return exec.last_status() == ARC_OK && !exec.stage_count() && !exec.boundary_ring_count();
    } catch (...) {
        return false;
    }
}

struct Report {
    std::string device;
    uint64_t vram = 0;
    std::array<Result, 2> cases{{{256, 4}, {512, 8}}};
    bool q8_compat_pass = false, negative_checks_pass = false, unloaded = false;
    bool golden_q4k_pass = false, unmatched_pin_endpoint_pass = false;

    bool pass() const {
        return unloaded && q8_compat_pass && negative_checks_pass &&
               golden_q4k_pass && unmatched_pin_endpoint_pass &&
               cases[0].pass() && cases[1].pass();
    }

    std::string json() const {
        std::ostringstream file;
        file.imbue(std::locale::classic());
        file << std::boolalpha << std::setprecision(17)
             << "{\"device_name\":" << std::quoted(device) << ",\"vram_bytes\":" << vram
             << ",\"warmups\":" << warmups << ",\"iterations\":" << iterations
             << ",\"cases\":[";
        auto errors = [&](const Error& e, bool valid) {
            if (!valid) { file << "null"; return; }
            file << "{\"relative_L2\":" << e.relative_L2 << ",\"max_abs_err\":" << e.max_abs_err
                 << ",\"pass\":" << e.pass() << '}';
        };
        for (size_t i = 0; i < cases.size(); ++i) {
            if (i) file << ',';
            const auto& r = cases[i];
            file << "{\"H\":" << r.H << ",\"M\":" << r.M << ",\"N_layers\":" << layers
                 << ",\"input_scale\":" << q4k_input_scale(r.H)
                 << ",\"layout\":" << ARCANE_IKC_LAYOUT_Q4_K_PACKED
                 << ",\"split\":[5,3],\"split_verified\":" << r.planned << ",\"fp64_oracle\":";
            errors(r.fp64, r.compared);
            file << ",\"monolithic_cpu_fp32\":";
            errors(r.fp32, r.compared);
            file << ",\"fp32_byte_exact\":" << r.exact
                 << ",\"kv_snapshot_pass\":" << r.snapshots
                 << ",\"cancel_pass\":" << r.cancelled
                 << ",\"teardown_pass\":" << r.released
                 << ",\"q8_compat_pass\":" << q8_compat_pass
                 << ",\"negative_checks_pass\":" << negative_checks_pass
                 << ",\"timings\":";
            if (r.timed) {
                file << '{';
                for (size_t j = 0; j < r.timings.size(); ++j) {
                    if (j) file << ',';
                    file << '"' << metrics[j] << "\":{\"median\":" << r.timings[j].median
                         << ",\"mean\":" << r.timings[j].mean << '}';
                }
                file << '}';
            } else file << "null";
            file << ",\"pass\":" << r.pass() << '}';
        }
        file << "],\"q8_compat_pass\":" << q8_compat_pass
             << ",\"negative_checks_pass\":" << negative_checks_pass
             << ",\"golden_q4k_pass\":" << golden_q4k_pass
             << ",\"unmatched_pin_endpoint_pass\":" << unmatched_pin_endpoint_pass
             << ",\"unloaded\":" << unloaded << ",\"pass\":" << pass() << "}\n";
        return file.str();
    }
};

void live(Report& report, char** argv) {
    CHECK(setenv("ARCANE_IKC_OPENCL_DEVICE_NAME", "B70", 1) == 0);
    {
        PluginRegistry registry;
        CHECK(registry.load_plugin(argv[1]));
        CHECK(registry.load_plugin(argv[2]));
        CHECK(registry.backend_id(0) == "ikc_opencl" && registry.backend_id(1) == "ref_ikc_cpu");
        std::string error;
        auto devices = registry.probe_devices(error);
        CHECK(error.empty() && devices.size() == 2);
        CHECK(devices[0].plugin_index == 0 && devices[0].vendor == ARCANE_VENDOR_INTEL_L0);
        CHECK(devices[1].plugin_index == 1 && devices[1].vendor == ARCANE_VENDOR_MOCK);
        const uint64_t want_layouts = ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q8_0_PLANAR_V0) |
                                      ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q4_K_PACKED);
        for (const auto& d : devices) {
            CHECK(d.info.capability_flags & ARCANE_CAP_KV_SNAPSHOT);
            CHECK((d.supported_layouts_mask & want_layouts) == want_layouts);
        }
        const std::string name = devices[0].info.name;
        CHECK(name.find("Arc") != std::string::npos && name.find("Pro B70") != std::string::npos);
        CHECK(std::all_of(name.begin(), name.end(), [](unsigned char c) {
            return c >= 32 && c <= 126 && c != '/' && c != '\\';
        }));
        report.device = name;
        report.vram = devices[0].info.vram_total;
        CHECK(report.vram > 0);
        std::printf("Stage 0 %s, %llu bytes (%.2f GiB) VRAM\n", name.c_str(),
                    static_cast<unsigned long long>(report.vram), double(report.vram) / kPlannerGiB);
        std::fflush(stdout);

        const bool neg_opencl = run_negative_checks(*registry.table(0), false);
        const bool neg_cpu = run_negative_checks(*registry.table(1), true);
        report.negative_checks_pass = neg_opencl && neg_cpu;
        std::printf("negative_checks_pass: OpenCL=%d CPU(incl. adjacent pin boundary)=%d\n",
                    (int)neg_opencl, (int)neg_cpu);
        CHECK(report.negative_checks_pass);

        report.golden_q4k_pass = run_golden_q4k_block_test();
        std::printf("golden_q4k_pass: %s\n", report.golden_q4k_pass ? "true" : "false");
        CHECK(report.golden_q4k_pass);

        report.unmatched_pin_endpoint_pass = check_unmatched_pin_endpoint(*registry.table(1));
        std::printf("unmatched_pin_endpoint_pass: %s\n",
                    report.unmatched_pin_endpoint_pass ? "true" : "false");
        CHECK(report.unmatched_pin_endpoint_pass);

        auto wait_ns = reinterpret_cast<WaitTime>(detail::find_library_symbol(
            devices[0].library->handle, "arcane_ikc_opencl_event_wait_ns"));
        CHECK(wait_ns);
        for (auto& r : report.cases) run_case(registry, wait_ns, r);

        report.q8_compat_pass = run_q8_compat(registry);
        std::printf("q8_compat_pass: %s\n", report.q8_compat_pass ? "true" : "false");
        devices.clear();
        registry.unload_all();
    }
#ifdef RTLD_NOLOAD
    for (int i = 2; i >= 1; --i) {
        void* module = dlopen(argv[i], RTLD_NOLOAD | RTLD_NOW);
        if (module) dlclose(module);
        CHECK(!module);
    }
#endif
    report.unloaded = true;
}
} // namespace

int main(int argc, char** argv) {
    if (argc != 3 && argc != 4) {
        std::fputs("usage: test_hybrid_q4k_b70_opencl_live <libikc_opencl.so> <libref_ikc_cpu.so> [json]\n", stderr);
        return 2;
    }
    Report report;
    try {
        live(report, argv);
    } catch (const std::runtime_error& e) {
        std::fprintf(stderr, "Live Q4_K check failed: %s\n", e.what());
    } catch (...) {
        std::fputs("Live Q4_K check failed\n", stderr);
    }
    const std::string text = report.json();
    std::fputs(text.c_str(), stdout);
    if (argc == 4) {
        try {
            std::ofstream file;
            file.exceptions(std::ios::badbit | std::ios::failbit);
            file.imbue(std::locale::classic());
            file.open(argv[3]);
            file << text;
            file.close();
        } catch (...) {
            std::fputs("Could not write JSON summary\n", stderr);
            return 1;
        }
    }
    if (!report.pass()) return 1;
    std::puts("PASS B70 OpenCL + CPU Q4_K, q8_0 compat, negative checks, KV snapshots, cancellation and unload");
    return 0;
}
