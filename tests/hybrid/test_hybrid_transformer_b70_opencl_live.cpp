#ifndef _GNU_SOURCE
#define _GNU_SOURCE 1
#endif

#include "arcane_hybrid_runtime.hpp"
#include "ikc_q4_k_common.h"
#include "ikc_q6_k_common.h"
#include "ikc_transformer_common.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <dlfcn.h>
#include <fstream>
#include <iomanip>
#include <limits>
#include <locale>
#include <numeric>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace {
using namespace arcane::hybrid;
#define CHECK(expr) do { if (!(expr)) throw std::runtime_error( \
    std::string("line ") + std::to_string(__LINE__) + " failed " #expr); } while (false)

constexpr uint32_t kHidden = 256;
constexpr uint32_t kLayers = 8;
constexpr uint32_t kStage1Begin = 5;
constexpr uint32_t kHeadDim = 64;
constexpr uint32_t kNHeads = kHidden / kHeadDim;   // 4
constexpr uint32_t kKvHeads = 2;
constexpr uint32_t kKvDim = kKvHeads * kHeadDim;   // 128
constexpr uint32_t kSlots = 2;
constexpr uint32_t kKvTokens = 16;
constexpr uint32_t kMaxRows = 8;
constexpr size_t kWarmups = 2, kIterations = 10;
constexpr uint32_t kManifestMagic = 0x4D434B49u;  // 'IKCM'
constexpr double kMatvecRelTol = 1e-4, kMatvecAbsTol = 1e-3;
constexpr double kTfRelTol = 1e-3, kTfAbsTol = 1e-2;
constexpr double kKvEquivRelTol = 1e-4, kKvEquivAbsTol = 1e-3;

using Matrix = std::vector<float>;
using WaitTime = uint64_t (*)(ArcEvent);
using Snapshots = std::vector<std::vector<uint8_t>>;

struct Manifest {
    uint32_t struct_size;
    uint32_t magic;
    uint32_t seed;
    uint32_t reserved;
};

Manifest make_manifest(uint32_t seed, uint32_t layout, uint32_t mode) {
    return {16, kManifestMagic, seed, IKC_MANIFEST_PACK_RESERVED(layout, mode)};
}

uint64_t now_ns() {
    timespec ts{};
    CHECK(clock_gettime(CLOCK_MONOTONIC, &ts) == 0);
    return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
}

double median_of(std::vector<double> v) {
    CHECK(!v.empty());
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    return (n % 2) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

double mean_of(const std::vector<double>& v) {
    CHECK(!v.empty());
    return std::accumulate(v.begin(), v.end(), 0.0) / double(v.size());
}

double fin(double x) { return std::isfinite(x) ? x : 0.0; }

std::string json_quote(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 2);
    out.push_back('"');
    static const char hex[] = "0123456789abcdef";
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20u) {
                    out += "\\u00";
                    out.push_back(hex[(c >> 4) & 0xFu]);
                    out.push_back(hex[c & 0xFu]);
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    out.push_back('"');
    return out;
}

// Independent IEEE-754 binary16 -> double conversion. Never calls ikc_* helpers.
double fp16_bits_to_double_indep(uint16_t h) {
    const bool neg = (h & 0x8000u) != 0;
    const uint32_t e = (h >> 10) & 0x1Fu;
    const uint32_t m = h & 0x3FFu;
    double v = 0.0;
    if (e == 0u) {
        v = std::ldexp(double(m), -24);  // subnormal m * 2^-24 (exact in binary64)
    } else if (e == 31u) {
        v = m ? std::numeric_limits<double>::quiet_NaN()
              : std::numeric_limits<double>::infinity();
    } else {
        v = std::ldexp(1.0 + double(m) / 1024.0, int(e) - 15);
    }
    return neg ? -v : v;
}

// Independent inline GGML dequantize_row_q6_K decode of one 210-byte super-block
// into 256 doubles. Calls NO ikc_q6_k_* helper (nor any shared FP16 helper).
void ggml_q6k_decode_block_indep(const uint8_t* blk210, double out[256]) {
    CHECK(blk210 && out);
    const uint16_t d_bits = uint16_t(blk210[208]) | (uint16_t(uint16_t(blk210[209]) << 8));
    const double d = fp16_bits_to_double_indep(d_bits);
    const uint8_t* ql = blk210;             // bytes [0..127]
    const uint8_t* qh = blk210 + 128;       // bytes [128..191]
    const int8_t* scales = reinterpret_cast<const int8_t*>(blk210 + 192);  // [192..207]
    for (uint32_t n = 0; n < 2u; ++n) {
        for (uint32_t l = 0; l < 32u; ++l) {
            const uint32_t is = l >> 4;  // 0 or 1 within the half
            const uint8_t q1 = uint8_t((ql[64u * n + l] & 0xFu) |
                                       (((qh[32u * n + l] >> 0) & 3u) << 4));
            const uint8_t q2 = uint8_t((ql[64u * n + l + 32u] & 0xFu) |
                                       (((qh[32u * n + l] >> 2) & 3u) << 4));
            const uint8_t q3 = uint8_t((ql[64u * n + l] >> 4) |
                                       (((qh[32u * n + l] >> 4) & 3u) << 4));
            const uint8_t q4 = uint8_t((ql[64u * n + l + 32u] >> 4) |
                                       (((qh[32u * n + l] >> 6) & 3u) << 4));
            out[n * 128u + l +  0u] = d * double(scales[n * 8u + is + 0u]) * double(int(q1) - 32);
            out[n * 128u + l + 32u] = d * double(scales[n * 8u + is + 2u]) * double(int(q2) - 32);
            out[n * 128u + l + 64u] = d * double(scales[n * 8u + is + 4u]) * double(int(q3) - 32);
            out[n * 128u + l + 96u] = d * double(scales[n * 8u + is + 6u]) * double(int(q4) - 32);
        }
    }
}

// Independent GGML block_q4_K decode (fixture weights for FP64 Transformer oracle).
void ggml_q4k_decode_block_indep(const uint8_t* blk144, double out[256]) {
    const double d = fp16_bits_to_double_indep(uint16_t(blk144[0]) | (uint16_t(uint16_t(blk144[1]) << 8)));
    const double dmin = fp16_bits_to_double_indep(uint16_t(blk144[2]) | (uint16_t(uint16_t(blk144[3]) << 8)));
    const uint8_t* sc = blk144 + 4;
    const uint8_t* qs = blk144 + 16;
    for (uint32_t g = 0; g < 8u; ++g) {
        uint32_t s = 0, m = 0;
        if (g < 4u) {
            s = sc[g] & 63u;
            m = sc[g + 4u] & 63u;
        } else {
            s = (sc[g + 4u] & 15u) | ((sc[g - 4u] >> 6) << 4);
            m = (sc[g + 4u] >> 4) | ((sc[g] >> 6) << 4);
        }
        for (uint32_t l = 0; l < 32u; ++l) {
            const uint32_t q = (qs[(g / 2u) * 32u + l] >> (4u * (g & 1u))) & 15u;
            out[g * 32u + l] = (d * double(s)) * double(q) - (dmin * double(m));
        }
    }
}

// Requirement 2: hand-coded 210-byte block_q6_K golden check (Astra P2 #3).
bool run_golden_q6k(double& max_abs_err_out) {
    uint8_t blk[IKC_Q6_K_BLOCK_BYTES];  // 210 bytes, hand-coded (no fill helper)
    for (uint32_t i = 0; i < 128u; ++i) blk[i] = uint8_t(1u + ((i * 37u + 11u) % 255u));
    for (uint32_t i = 0; i < 64u; ++i) blk[128u + i] = uint8_t(1u + ((i * 53u + 7u) % 255u));
    const int8_t scale_vals[16] = {
        -64, 1, -1, 63, -127, 127, 5, -33,
        17, -128, 40, -7, -99, 80, -15, 100
    };
    static_assert(sizeof(scale_vals) == 16, "16 Q6_K sub-scales");
    std::memcpy(blk + 192, scale_vals, 16);
    const uint16_t d_bits = 0x3A66u;  // normal positive FP16 (~0.7998, not 1.0)
    CHECK(d_bits >= 0x0400u && d_bits < 0x7C00u);
    blk[208] = uint8_t(d_bits & 0xFFu);
    blk[209] = uint8_t(d_bits >> 8);

    int pos_scales = 0, neg_scales = 0, nonzero_ql = 0, nonzero_qh = 0;
    for (int s : scale_vals) {
        if (s > 0) ++pos_scales;
        if (s < 0) ++neg_scales;
    }
    for (uint32_t i = 0; i < 128u; ++i) if (blk[i]) ++nonzero_ql;
    for (uint32_t i = 0; i < 64u; ++i) if (blk[128u + i]) ++nonzero_qh;
    CHECK(pos_scales >= 4 && neg_scales >= 4);
    CHECK(nonzero_ql == 128 && nonzero_qh == 64);

    // Independent decode for all 256 columns (block-level plus per-element
    // spot decomposition so the inline GGML mapping is exercised both ways).
    double expected_block[256];
    ggml_q6k_decode_block_indep(blk, expected_block);

    double max_err = 0.0, wmin = 0.0, wmax = 0.0;
    int pos_vals = 0, neg_vals = 0;
    for (uint32_t col = 0; col < 256u; ++col) {
        const float got_f = ikc_q6_k_dequant_elem(blk, col);
        const double got = double(got_f);
        const double expd = expected_block[col];

        // Second independent inline check: explicit quadrant formula from col.
        const uint32_t half = col / 128u;
        const uint32_t sub = (col % 128u) / 32u;
        const uint32_t l = col % 32u;
        const uint32_t is = l / 16u;
        uint32_t q6 = 0, sc_idx = 0;
        const uint8_t* ql = blk;
        const uint8_t* qh = blk + 128;
        const int8_t* sc = reinterpret_cast<const int8_t*>(blk + 192);
        if (sub == 0u) {
            q6 = (ql[64u * half + l] & 0xFu) | (((qh[32u * half + l] >> 0) & 3u) << 4);
            sc_idx = 8u * half + is + 0u;
        } else if (sub == 1u) {
            q6 = (ql[64u * half + l + 32u] & 0xFu) | (((qh[32u * half + l] >> 2) & 3u) << 4);
            sc_idx = 8u * half + is + 2u;
        } else if (sub == 2u) {
            q6 = (ql[64u * half + l] >> 4) | (((qh[32u * half + l] >> 4) & 3u) << 4);
            sc_idx = 8u * half + is + 4u;
        } else {
            q6 = (ql[64u * half + l + 32u] >> 4) | (((qh[32u * half + l] >> 6) & 3u) << 4);
            sc_idx = 8u * half + is + 6u;
        }
        const double inline_val = fp16_bits_to_double_indep(d_bits) *
                                  double(sc[sc_idx]) * double(int32_t(q6) - 32);
        CHECK(std::abs(inline_val - expd) < 1e-12);

        CHECK(std::isfinite(got));
        max_err = std::max(max_err, std::abs(got - expd));
        if (col == 0) { wmin = wmax = expd; }
        wmin = std::min(wmin, expd);
        wmax = std::max(wmax, expd);
        if (got > 0.0) ++pos_vals;
        if (got < 0.0) ++neg_vals;
    }
    max_abs_err_out = max_err;
    std::fprintf(stderr, "golden Q6_K block: max_abs_err=%.9g range=[%.6g, %.6g] pos=%d neg=%d\n",
                 max_err, wmin, wmax, pos_vals, neg_vals);
    return max_err <= 1e-12 && pos_vals > 32 && neg_vals > 32 && wmin < 0.0 && wmax > 0.0;
}

// Requirement 3: unmatched pin + bytes endpoint rejection on CPU plugin.
// Called while no other pins exist on this backend so `pin + bytes` cannot
// alias an adjacent pin's base. Normal and end-adjacent interior ranges pass.
bool check_unmatched_pin_endpoint(const ArcBackendV1& v) {
    constexpr uint64_t pin_bytes = 512, buf_bytes = 4096;
    bool ok = true;
    ArcDevice dev = 0;
    ArcStream stream = 0;
    ArcEvent event = 0;
    ArcBuffer buf = 0;
    void* pin = nullptr;

    auto do_ok = [&](bool cond) { if (!cond) ok = false; };
    do_ok(v.open(0, &dev) == ARC_OK && dev != 0);
    if (dev) {
        do_ok(v.stream_create(dev, &stream) == ARC_OK && stream != 0);
        do_ok(v.event_create(dev, &event) == ARC_OK && event != 0);
        do_ok(v.alloc(dev, buf_bytes, 64, &buf) == ARC_OK && buf != 0);
        do_ok(v.host_pin_alloc(dev, pin_bytes, &pin) == ARC_OK && pin != nullptr);

        if (pin) {
            std::memset(pin, 0x5A, pin_bytes);
            uint8_t* base = static_cast<uint8_t*>(pin);
            // Normal full-pin and interior ranges pass.
            do_ok(v.d2h_async(stream, base, buf, pin_bytes, event) == ARC_OK);
            do_ok(v.event_wait(event, UINT64_MAX) == ARC_OK);
            do_ok(v.d2h_async(stream, base + 64, buf, 128, event) == ARC_OK);
            do_ok(v.event_wait(event, UINT64_MAX) == ARC_OK);
            // Adjacent-to-end interior range [end - 16, end) passes.
            do_ok(v.d2h_async(stream, base + pin_bytes - 16, buf, 16, event) == ARC_OK);
            do_ok(v.event_wait(event, UINT64_MAX) == ARC_OK);
            do_ok(v.h2d_async(stream, buf, base + 32, 64, event) == ARC_OK);
            do_ok(v.event_wait(event, UINT64_MAX) == ARC_OK);

            // Unmatched endpoint `pin + bytes` must be rejected with ARC_INVALID.
            do_ok(v.d2h_async(stream, base + pin_bytes, buf, 16, event) == ARC_INVALID);
            do_ok(v.d2h_async(stream, base + pin_bytes, buf, 1, event) == ARC_INVALID);
            do_ok(v.h2d_async(stream, buf, base + pin_bytes, 16, event) == ARC_INVALID);
            // Overhangs straddling the pin end are also rejected.
            do_ok(v.d2h_async(stream, base + pin_bytes - 8, buf, 16, event) == ARC_INVALID);
            do_ok(v.d2h_async(stream, base + 1, buf, pin_bytes, event) == ARC_INVALID);
            // Interior non-base pointer is not a valid pin_free base.
            do_ok(v.host_pin_free(dev, base + 8) == ARC_INVALID);

            do_ok(v.host_pin_free(dev, pin) == ARC_OK);
            pin = nullptr;
        }
        // Reverse acquisition order: buf, event, stream, dev.
        do_ok(v.free(dev, buf) == ARC_OK);
        buf = 0;
        do_ok(v.event_destroy(event) == ARC_OK);
        event = 0;
        do_ok(v.stream_destroy(stream) == ARC_OK);
        stream = 0;
        do_ok(v.close(dev) == ARC_OK);
        dev = 0;
    }
    return ok;
}

bool check_layout_caps(const ArcBackendV1& v) {
    ArcDevice dev = 0;
    bool ok = v.open(0, &dev) == ARC_OK && dev != 0;
    if (!dev) return false;
    uint64_t mask = 0, caps = 0;
    uint32_t mb = sizeof(mask), cb = sizeof(caps), size_probe = 0;
    if (v.query_capabilities(dev, "supported_layouts_mask", nullptr, &size_probe) == ARC_OK &&
        size_probe != sizeof(uint64_t)) ok = false;
    if (v.query_capabilities(dev, "supported_layouts_mask", &mask, &mb) != ARC_OK ||
        mb != sizeof(uint64_t)) ok = false;
    const uint64_t want = ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q8_0_PLANAR_V0) |
                          ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q4_K_PACKED) |
                          ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q6_K_PACKED);
    if ((mask & want) != want) ok = false;
    if (v.query_capabilities(dev, "capability_flags", &caps, &cb) == ARC_OK &&
        cb == sizeof(uint64_t)) {
        if (!(caps & ARCANE_CAP_KV_SNAPSHOT)) ok = false;
    }
    ArcKvSnapshotV1 snap{};
    uint32_t sb = sizeof(snap);
    if (v.query_capabilities(dev, "kv_snapshot_v1", &snap, &sb) == ARC_OK && sb == sizeof(snap) &&
        snap.struct_size == sizeof(snap) && snap.abi_version == ARCANE_BACKEND_ABI_V1 &&
        snap.bytes && snap.save && snap.restore) {
    } else ok = false;
    if (v.close(dev) != ARC_OK) ok = false;
    return ok;
}

ArcStageDesc base_desc(uint32_t hidden, uint32_t kv_heads, uint32_t head_dim,
                       const Manifest* manifest) {
    ArcStageDesc d{};
    d.struct_size = sizeof(d);
    d.model_family = 0x494B43u;
    d.layer_begin = 0;
    d.layer_end = 2;
    d.hidden = hidden;
    d.max_rows = kMaxRows;
    d.kv_heads = kv_heads;
    d.head_dim = head_dim;
    d.slots = kSlots;
    d.kv_dtype = ARC_DT_BF16;
    d.wire_dtype = ARC_DT_FP32;
    d.kv_tokens = kKvTokens;
    d.weight_manifest = manifest;
    d.weight_manifest_bytes = manifest ? sizeof(Manifest) : 0;
    return d;
}

bool expect_pool_invalid(const ArcBackendV1& v, ArcDevice dev, const ArcStageDesc& d) {
    ArcKvPool pool = 0;
    const ArcStatus st = v.kv_pool_create(dev, &d, &pool);
    bool ok = (st == ARC_INVALID && pool == 0);
    if (pool) {
        if (v.kv_pool_destroy(pool) != ARC_OK) ok = false;
    }
    return ok;
}

bool expect_stage_invalid(const ArcBackendV1& v, ArcDevice dev, ArcKvPool pool,
                          const ArcStageDesc& sd) {
    ArcStageOpen so{};
    so.struct_size = sizeof(so);
    so.kv_pool = pool;
    so.desc = &sd;
    ArcStage stage = 0;
    const ArcStatus st = v.stage_open(dev, &so, &stage);
    bool ok = (st == ARC_INVALID && stage == 0);
    if (stage) {
        if (v.stage_close(stage) != ARC_OK) ok = false;
    }
    return ok;
}

// Requirement 7: negative checks on one plugin (OpenCL or CPU).
bool run_negative_checks(const ArcBackendV1& v) {
    bool ok = true;
    auto req = [&](bool cond) { if (!cond) ok = false; };
    const Manifest q4m1 = make_manifest(0x77u, ARCANE_IKC_LAYOUT_Q4_K_PACKED, 1u);
    const Manifest q6m1 = make_manifest(0x77u, ARCANE_IKC_LAYOUT_Q6_K_PACKED, 1u);
    const Manifest q6m0 = make_manifest(0x77u, ARCANE_IKC_LAYOUT_Q6_K_PACKED, 0u);

    ArcDevice dev = 0;
    req(v.open(0, &dev) == ARC_OK && dev != 0);
    if (!dev) return false;

    // Positive controls so failures below cannot be blamed on a bad base desc.
    {
        ArcKvPool pool = 0;
        const ArcStageDesc pd = base_desc(256, kKvHeads, kHeadDim, &q4m1);
        req(v.kv_pool_create(dev, &pd, &pool) == ARC_OK && pool != 0);
        if (pool) req(v.kv_pool_destroy(pool) == ARC_OK);
        pool = 0;
        const ArcStageDesc pq6 = base_desc(256, kKvHeads, kHeadDim, &q6m1);
        req(v.kv_pool_create(dev, &pq6, &pool) == ARC_OK && pool != 0);
        if (pool) req(v.kv_pool_destroy(pool) == ARC_OK);
    }

    // 1. mode=2 rejected at pool_create and stage_open.
    {
        const Manifest m2 = make_manifest(0x77u, ARCANE_IKC_LAYOUT_Q4_K_PACKED, 2u);
        req(expect_pool_invalid(v, dev, base_desc(256, kKvHeads, kHeadDim, &m2)));
        const Manifest m2q6 = make_manifest(0x77u, ARCANE_IKC_LAYOUT_Q6_K_PACKED, 2u);
        req(expect_pool_invalid(v, dev, base_desc(256, kKvHeads, kHeadDim, &m2q6)));
        ArcKvPool pool = 0;
        const ArcStageDesc pd = base_desc(256, kKvHeads, kHeadDim, &q4m1);
        req(v.kv_pool_create(dev, &pd, &pool) == ARC_OK && pool != 0);
        if (pool) {
            req(expect_stage_invalid(v, dev, pool, base_desc(256, kKvHeads, kHeadDim, &m2)));
            // Odd head_dim and non-dividing kv_heads at stage_open on valid pool.
            ArcStageDesc sd_odd = base_desc(256, kKvHeads, 63u, &q4m1);
            req(expect_stage_invalid(v, dev, pool, sd_odd));
            ArcStageDesc sd_kv3 = base_desc(256, 3u, kHeadDim, &q4m1);
            req(expect_stage_invalid(v, dev, pool, sd_kv3));
            req(v.kv_pool_destroy(pool) == ARC_OK);
        }
    }

    // 2. mode=1 + Q8_0 (both layout field 1 and field 0 alias to layout 1).
    {
        const Manifest mq8a = make_manifest(0x77u, ARCANE_IKC_LAYOUT_Q8_0_PLANAR_V0, 1u);
        const Manifest mq8b = {16, kManifestMagic, 0x77u, IKC_MANIFEST_PACK_RESERVED(0u, 1u)};
        req(expect_pool_invalid(v, dev, base_desc(256, kKvHeads, kHeadDim, &mq8a)));
        req(expect_pool_invalid(v, dev, base_desc(256, kKvHeads, kHeadDim, &mq8b)));
        ArcKvPool pool = 0;
        const ArcStageDesc pd = base_desc(256, kKvHeads, kHeadDim, &q4m1);
        req(v.kv_pool_create(dev, &pd, &pool) == ARC_OK && pool != 0);
        if (pool) {
            req(expect_stage_invalid(v, dev, pool, base_desc(256, kKvHeads, kHeadDim, &mq8a)));
            req(expect_stage_invalid(v, dev, pool, base_desc(256, kKvHeads, kHeadDim, &mq8b)));
            req(v.kv_pool_destroy(pool) == ARC_OK);
        }
    }

    // 3. Odd head_dim rejected at kv_pool_create.
    req(expect_pool_invalid(v, dev, base_desc(256, kKvHeads, 63u, &q4m1)));
    req(expect_pool_invalid(v, dev, base_desc(256, kKvHeads, 65u, &q6m1)));

    // 4. kv_heads not dividing n_heads (n_heads = 256/64 = 4; kv_heads = 3).
    req(expect_pool_invalid(v, dev, base_desc(256, 3u, kHeadDim, &q4m1)));
    req(expect_pool_invalid(v, dev, base_desc(256, 3u, kHeadDim, &q6m1)));

    // 5. pool->mode != stage->mode (everything else identical, same seed/layout).
    for (uint32_t layout : {ARCANE_IKC_LAYOUT_Q4_K_PACKED, ARCANE_IKC_LAYOUT_Q6_K_PACKED}) {
        for (int dir = 0; dir < 2; ++dir) {
            const uint32_t pm = dir == 0 ? 0u : 1u, sm = dir == 0 ? 1u : 0u;
            const Manifest mp = make_manifest(0x55u, layout, pm);
            const Manifest ms = make_manifest(0x55u, layout, sm);
            ArcKvPool pool = 0;
            const ArcStageDesc pd = base_desc(256, kKvHeads, kHeadDim, &mp);
            req(v.kv_pool_create(dev, &pd, &pool) == ARC_OK && pool != 0);
            if (pool) {
                req(expect_stage_invalid(v, dev, pool, base_desc(256, kKvHeads, kHeadDim, &ms)));
                if (dir == 1) {
                    // Positive control with matching mode also opens and closes.
                    ArcStageOpen so{};
                    so.struct_size = sizeof(so);
                    so.kv_pool = pool;
                    const ArcStageDesc sd_ok = base_desc(256, kKvHeads, kHeadDim, &mp);
                    so.desc = &sd_ok;
                    ArcStage st = 0;
                    const ArcStatus sst = v.stage_open(dev, &so, &st);
                    req(sst == ARC_OK && st != 0);
                    if (st) req(v.stage_close(st) == ARC_OK);
                }
                req(v.kv_pool_destroy(pool) == ARC_OK);
            }
        }
    }

    // 6. Q6_K with hidden=128 (mode 0 and mode 1 at pool_create; stage_open on Q6_K pool).
    req(expect_pool_invalid(v, dev, base_desc(128, kKvHeads, kHeadDim, &q6m0)));
    req(expect_pool_invalid(v, dev, base_desc(128, kKvHeads, kHeadDim, &q6m1)));
    {
        ArcKvPool pool = 0;
        const ArcStageDesc pd = base_desc(256, kKvHeads, kHeadDim, &q6m1);
        req(v.kv_pool_create(dev, &pd, &pool) == ARC_OK && pool != 0);
        if (pool) {
            req(expect_stage_invalid(v, dev, pool, base_desc(128, kKvHeads, kHeadDim, &q6m1)));
            req(expect_stage_invalid(v, dev, pool, base_desc(128, kKvHeads, kHeadDim, &q6m0)));
            req(v.kv_pool_destroy(pool) == ARC_OK);
        }
    }
    req(v.close(dev) == ARC_OK);  // fails if any pool/stage/child leaked on dev
    return ok;
}

// Planner profile tuned so OpenCL [0,5) -> ring -> CPU [5,8) is the unique
// minimum-peak two-stage plan. cb overrides runtime kv_tokens/slots/max_rows.
ModelProfile make_model_profile(uint64_t weight_bytes_per_layer) {
    ModelProfile m;
    m.hidden_size = kHidden;
    m.default_ctx_tokens = 256;
    m.default_slots = kSlots;
    for (uint32_t i = 0; i < kLayers; ++i) {
        LayerProfile l;
        l.layer_idx = i;
        l.weight_bytes = weight_bytes_per_layer;
        l.kv_bytes_per_token = (i < 5 ? 4u : 14u) * 64u * 4u;
        m.layers.push_back(l);
    }
    return m;
}

// Build dequantized FP64 weights and norm weights for global layers 0..7 using
// the exact deterministic fixture generators and independent GGML dequantizers.
struct TfRefWeights {
    uint32_t H = kHidden, hd = kHeadDim, kv_heads = kKvHeads;
    uint32_t n_heads = kNHeads, kv_dim = kKvDim, ffn = kHidden;
    std::vector<double> mats[kLayers][IKC_TF_M_COUNT];
    std::vector<float> norms[kLayers][2];
};

void build_tf_ref_weights(TfRefWeights& rw, uint32_t layout, uint32_t H, uint32_t hd,
                          uint32_t kv_heads, uint32_t seed) {
    rw.H = H;
    rw.hd = hd;
    rw.kv_heads = kv_heads;
    rw.n_heads = H / hd;
    rw.kv_dim = kv_heads * hd;
    rw.ffn = ikc_tf_ffn_dim(H);
    CHECK(rw.ffn == H);
    static const uint32_t roles[IKC_TF_M_COUNT] = {
        IKC_TF_ROLE_WQ, IKC_TF_ROLE_WK, IKC_TF_ROLE_WV, IKC_TF_ROLE_WO,
        IKC_TF_ROLE_WGATE, IKC_TF_ROLE_WUP, IKC_TF_ROLE_WDOWN
    };
    const size_t blk_bytes = layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED
        ? IKC_Q4_K_BLOCK_BYTES : IKC_Q6_K_BLOCK_BYTES;
    const size_t row_bytes = (size_t)(H / 256u) * blk_bytes;
    std::vector<uint8_t> row(row_bytes);
    double block_vals[256];
    for (uint32_t gl = 0; gl < kLayers; ++gl) {
        for (uint32_t which = 0; which < 2u; ++which) {
            rw.norms[gl][which].resize(H);
            ikc_tf_fill_norm(rw.norms[gl][which].data(), gl,
                             which == 0u ? IKC_TF_ROLE_ATTN_NORM : IKC_TF_ROLE_FFN_NORM,
                             H, seed);
        }
        for (uint32_t m = 0; m < IKC_TF_M_COUNT; ++m) {
            const uint32_t n_out = (m == IKC_TF_M_WK || m == IKC_TF_M_WV) ? rw.kv_dim : H;
            const uint32_t rseed = ikc_tf_role_seed(seed, roles[m]);
            rw.mats[gl][m].assign(size_t(n_out) * H, 0.0);
            for (uint32_t n = 0; n < n_out; ++n) {
                const uint32_t rs = rseed ^ (n * 0x85EBCA6Bu);
                if (layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED) {
                    CHECK(ikc_tf_q4_k_fill_row(row.data(), gl, H, rs) == 1);
                } else {
                    CHECK(ikc_q6_k_fill_row(row.data(), gl, H, rs) == 1);
                }
                for (uint32_t k = 0; k < H; ++k) {
                    if (k % 256u == 0u) {
                        const uint8_t* blk = row.data() + (size_t)(k / 256u) * blk_bytes;
                        if (layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED)
                            ggml_q4k_decode_block_indep(blk, block_vals);
                        else
                            ggml_q6k_decode_block_indep(blk, block_vals);
                    }
                    rw.mats[gl][m][size_t(n) * H + k] = block_vals[k % 256u];
                }
            }
        }
    }
}

// Independent FP64 autoregressive Transformer reference with exact 16-bit
// KV round-trip on store and cached K/V lookup on load.
struct TfRefState {
    const TfRefWeights* w = nullptr;
    uint32_t kv_dtype = ARC_DT_BF16;
    uint32_t slots = kSlots, kv_tokens = kKvTokens;
    std::vector<double> K, V;

    TfRefState(const TfRefWeights& w_, uint32_t kv_dtype_)
        : w(&w_), kv_dtype(kv_dtype_), slots(kSlots), kv_tokens(kKvTokens),
          K(size_t(kLayers) * slots * kv_tokens * w_.kv_dim, 0.0),
          V(size_t(kLayers) * slots * kv_tokens * w_.kv_dim, 0.0) {}

    double round_kv(double x) const {
        const float f = static_cast<float>(x);
        if (kv_dtype == ARC_DT_BF16)
            return double(ikc_tf_bf16_to_fp32(ikc_tf_fp32_to_bf16(f)));
        return double(ikc_tf_fp16_to_fp32(ikc_tf_fp32_to_fp16(f)));
    }

    size_t kidx(uint32_t gl, uint32_t slot, uint32_t t, uint32_t j) const {
        return ((size_t(gl) * slots + slot) * kv_tokens + t) * w->kv_dim + j;
    }

    void matvec(const std::vector<double>& W, uint32_t n_out,
                const std::vector<double>& in, std::vector<double>& out, uint32_t rows) const {
        const uint32_t H = w->H;
        out.resize(size_t(rows) * n_out);
        for (uint32_t r = 0; r < rows; ++r) {
            for (uint32_t n = 0; n < n_out; ++n) {
                const double* wr = &W[size_t(n) * H];
                const double* xr = &in[size_t(r) * H];
                double acc = 0.0;
                for (uint32_t k = 0; k < H; ++k) acc += wr[k] * xr[k];
                out[size_t(r) * n_out + n] = acc;
            }
        }
    }

    void forward(std::vector<double>& x, uint32_t rows, uint32_t slot, uint64_t position) {
        const uint32_t H = w->H, hd = w->hd, kv_heads = w->kv_heads, n_heads = w->n_heads;
        const uint32_t kv_dim = w->kv_dim, gqa_group = n_heads / kv_heads;
        CHECK(slot < slots && position + rows <= kv_tokens);
        std::vector<double> xn(size_t(rows) * H), q, k, v;
        std::vector<double> attn(size_t(rows) * H), proj, xn2(size_t(rows) * H);
        std::vector<double> gate, up, act(size_t(rows) * H), down, sc(kv_tokens);

        for (uint32_t gl = 0; gl < kLayers; ++gl) {
            // 1. Pre-attn RMSNorm.
            for (uint32_t r = 0; r < rows; ++r) {
                double ms = 0.0;
                for (uint32_t c = 0; c < H; ++c) {
                    const double v0 = x[size_t(r) * H + c];
                    ms += v0 * v0;
                }
                const double inv = 1.0 / std::sqrt(ms / double(H) + double(IKC_TF_RMS_EPS));
                for (uint32_t c = 0; c < H; ++c)
                    xn[size_t(r) * H + c] = x[size_t(r) * H + c] * inv * double(w->norms[gl][0][c]);
            }
            // 2. Q/K/V projections.
            matvec(w->mats[gl][IKC_TF_M_WQ], H, xn, q, rows);
            matvec(w->mats[gl][IKC_TF_M_WK], kv_dim, xn, k, rows);
            matvec(w->mats[gl][IKC_TF_M_WV], kv_dim, xn, v, rows);

            // 3. RoPE on adjacent pairs (stride H for Q, stride kv_dim for K).
            for (uint32_t r = 0; r < rows; ++r) {
                for (uint32_t j = 0; j < hd / 2u; ++j) {
                    const double freq = 1.0 / std::pow(double(IKC_TF_ROPE_THETA),
                                                       double(2u * j) / double(hd));
                    const double ang = double(position + r) * freq;
                    const double cs = std::cos(ang), sn = std::sin(ang);
                    for (uint32_t h = 0; h < n_heads; ++h) {
                        const size_t idx = size_t(r) * H + size_t(h) * hd + 2u * j;
                        const double a0 = q[idx], a1 = q[idx + 1u];
                        q[idx] = a0 * cs - a1 * sn;
                        q[idx + 1u] = a0 * sn + a1 * cs;
                    }
                    for (uint32_t h = 0; h < kv_heads; ++h) {
                        const size_t idx = size_t(r) * kv_dim + size_t(h) * hd + 2u * j;
                        const double a0 = k[idx], a1 = k[idx + 1u];
                        k[idx] = a0 * cs - a1 * sn;
                        k[idx + 1u] = a0 * sn + a1 * cs;
                    }
                }
            }

            // 4. KV cache store with exact 16-bit RNE round-trip.
            for (uint32_t r = 0; r < rows; ++r) {
                const uint32_t t = uint32_t(position) + r;
                for (uint32_t j = 0; j < kv_dim; ++j) {
                    K[kidx(gl, slot, t, j)] = round_kv(k[size_t(r) * kv_dim + j]);
                    V[kidx(gl, slot, t, j)] = round_kv(v[size_t(r) * kv_dim + j]);
                }
            }

            // 5. Causal GQA softmax over cached K/V values.
            const double inv_hd_scale = 1.0 / std::sqrt(double(hd));
            for (uint32_t r = 0; r < rows; ++r) {
                const uint32_t max_t = uint32_t(position) + r;
                for (uint32_t h = 0; h < n_heads; ++h) {
                    const uint32_t kvh = h / gqa_group;
                    double m = -std::numeric_limits<double>::infinity(), lsum = 0.0;
                    for (uint32_t t = 0; t <= max_t; ++t) {
                        double dot = 0.0;
                        for (uint32_t j = 0; j < hd; ++j)
                            dot += q[size_t(r) * H + h * hd + j] * K[kidx(gl, slot, t, kvh * hd + j)];
                        sc[t] = dot * inv_hd_scale;
                        if (sc[t] > m) m = sc[t];
                    }
                    for (uint32_t t = 0; t <= max_t; ++t) {
                        sc[t] = std::exp(sc[t] - m);
                        lsum += sc[t];
                    }
                    for (uint32_t j = 0; j < hd; ++j) {
                        double acc = 0.0;
                        for (uint32_t t = 0; t <= max_t; ++t)
                            acc += sc[t] * V[kidx(gl, slot, t, kvh * hd + j)];
                        attn[size_t(r) * H + h * hd + j] = acc / lsum;
                    }
                }
            }

            // 6. O projection + residual.
            matvec(w->mats[gl][IKC_TF_M_WO], H, attn, proj, rows);
            for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

            // 7. Pre-FFN RMSNorm.
            for (uint32_t r = 0; r < rows; ++r) {
                double ms = 0.0;
                for (uint32_t c = 0; c < H; ++c) {
                    const double v0 = x[size_t(r) * H + c];
                    ms += v0 * v0;
                }
                const double inv = 1.0 / std::sqrt(ms / double(H) + double(IKC_TF_RMS_EPS));
                for (uint32_t c = 0; c < H; ++c)
                    xn2[size_t(r) * H + c] = x[size_t(r) * H + c] * inv * double(w->norms[gl][1][c]);
            }

            // 8. SwiGLU FFN + residual (ffn_dim == H).
            matvec(w->mats[gl][IKC_TF_M_WGATE], w->ffn, xn2, gate, rows);
            matvec(w->mats[gl][IKC_TF_M_WUP], w->ffn, xn2, up, rows);
            for (size_t i = 0; i < gate.size(); ++i) {
                const double g = gate[i];
                act[i] = (g / (1.0 + std::exp(-g))) * up[i];
            }
            matvec(w->mats[gl][IKC_TF_M_WDOWN], H, act, down, rows);
            for (size_t i = 0; i < x.size(); ++i) x[i] += down[i];
        }
    }
};

struct ErrorStat {
    double relative_L2 = 0, max_abs_err = 0;
    double rel_tol = 1e-4, abs_tol = 1e-3;
    bool ok() const {
        return std::isfinite(relative_L2) && std::isfinite(max_abs_err) &&
               relative_L2 >= 0.0 && max_abs_err >= 0.0 &&
               relative_L2 <= rel_tol && max_abs_err <= abs_tol;
    }
};

ErrorStat compare_err(const std::vector<float>& actual, const std::vector<double>& ref,
                      double rel_tol, double abs_tol) {
    CHECK(actual.size() == ref.size() && !actual.empty());
    double max_abs = 0.0, diff2 = 0.0, norm2 = 0.0;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double a = actual[i], e = ref[i];
        CHECK(std::isfinite(a) && std::isfinite(e));
        const double delta = a - e;
        max_abs = std::max(max_abs, std::abs(delta));
        diff2 += delta * delta;
        norm2 += e * e;
    }
    CHECK(norm2 > 0.0 && std::isfinite(norm2) && std::isfinite(diff2));
    return {std::sqrt(diff2 / norm2), max_abs, rel_tol, abs_tol};
}

// CPU monolithic stage_forward [0,8) helper (RAII reverse-order release).
struct CpuResources {
    const ArcBackendV1& v;
    ArcDevice dev = 0;
    ArcStream stream = 0;
    ArcEvent event = 0;
    ArcBuffer buf = 0;
    ArcKvPool pool = 0;
    ArcStage stage = 0;

    explicit CpuResources(const ArcBackendV1& api) : v(api) {}
    CpuResources(const CpuResources&) = delete;
    CpuResources& operator=(const CpuResources&) = delete;
    ~CpuResources() { (void)release(); }

    bool release() {
        bool ok = true;
        if (stage) { const ArcStatus s = v.stage_close(std::exchange(stage, 0)); ok = (s == ARC_OK) && ok; }
        if (pool)  { const ArcStatus s = v.kv_pool_destroy(std::exchange(pool, 0)); ok = (s == ARC_OK) && ok; }
        if (buf)   { const ArcStatus s = v.free(dev, std::exchange(buf, 0)); ok = (s == ARC_OK) && ok; }
        if (event) { const ArcStatus s = v.event_destroy(std::exchange(event, 0)); ok = (s == ARC_OK) && ok; }
        if (stream){ const ArcStatus s = v.stream_destroy(std::exchange(stream, 0)); ok = (s == ARC_OK) && ok; }
        if (dev)   { const ArcStatus s = v.close(std::exchange(dev, 0)); ok = (s == ARC_OK) && ok; }
        return ok;
    }
};

Matrix monolithic_cpu(const ArcBackendV1& v, const Matrix& input, uint32_t H, uint32_t rows,
                      uint32_t layer_begin, uint32_t layer_end, const Manifest& manifest,
                      bool& release_ok) {
    CHECK(input.size() == size_t(rows) * H);
    Matrix result(input.size());
    const size_t bytes = input.size() * sizeof(float);
    CpuResources r(v);
    CHECK(v.open(0, &r.dev) == ARC_OK);
    CHECK(v.stream_create(r.dev, &r.stream) == ARC_OK);
    CHECK(v.event_create(r.dev, &r.event) == ARC_OK);
    CHECK(v.alloc(r.dev, bytes, 64, &r.buf) == ARC_OK);
    ArcStageDesc d = base_desc(H, 4u, 64u, &manifest);
    d.layer_begin = layer_begin;
    d.layer_end = layer_end;
    d.max_rows = rows;
    d.kv_tokens = kKvTokens;
    d.slots = kSlots;
    CHECK(v.kv_pool_create(r.dev, &d, &r.pool) == ARC_OK);
    ArcStageOpen args{};
    args.struct_size = sizeof(args);
    args.desc = &d;
    args.kv_pool = r.pool;
    CHECK(v.stage_open(r.dev, &args, &r.stage) == ARC_OK);
    CHECK(v.h2d_async(r.stream, r.buf, input.data(), bytes, r.event) == ARC_OK);
    CHECK(v.event_wait(r.event, UINT64_MAX) == ARC_OK);
    CHECK(v.stage_forward(r.stage, r.buf, rows, 0u, 0, r.stream, r.event) == ARC_OK);
    CHECK(v.event_wait(r.event, UINT64_MAX) == ARC_OK);
    CHECK(v.d2h_async(r.stream, result.data(), r.buf, bytes, r.event) == ARC_OK);
    CHECK(v.event_wait(r.event, UINT64_MAX) == ARC_OK);
    release_ok = r.release();
    CHECK(release_ok);
    return result;
}

struct StepTiming {
    double gpu_ms = 0, ring_ms = 0, cpu_ms = 0, total_ms = 0;
};

struct TimingStat {
    double median = 0, mean = 0;
};

// Runs one pipeline forward through HybridPipelineExecutor and measures the
// stage0 -> boundary ring -> stage1 wall segments via DoubleBufferedBoundaryRing.
StepTiming run_timed_forward(HybridPipelineExecutor& exec, uint64_t& expected_seq,
                             WaitTime wait_ns, Matrix& input, Matrix& output, uint32_t rows) {
    CHECK(input.size() == size_t(rows) * kHidden && output.size() == input.size());
    const size_t bytes = input.size() * sizeof(float);
    arcane_activation_desc_t in{}, out{};
    in.data = input.data(); in.size_bytes = bytes; in.rows = rows; in.cols = kHidden;
    in.dtype = ARC_DT_FP32;
    out.data = output.data(); out.size_bytes = bytes; out.rows = rows; out.cols = kHidden;
    out.dtype = ARC_DT_FP32;

    const uint64_t seq = expected_seq++;
    uint64_t gpu_end = 0;
    exec.set_progress_callback([&](size_t s) { if (s == 0u) gpu_end = now_ns(); });
    const uint64_t start = now_ns();
    const ArcStatus status = exec.run_forward(in, out);
    const uint64_t end = now_ns();
    exec.set_progress_callback({});
    CHECK(status == ARC_OK && exec.completed_stages() == 2 && gpu_end != 0);

    const auto* ring = exec.boundary_ring(0);
    CHECK(ring && exec.boundary_ring_count() == 1);
    const size_t slot = DoubleBufferedBoundaryRing::slot_for_sequence(seq);
    CHECK(!ring->occupied(slot) && ring->sequence(slot) == seq && ring->size_bytes(slot) == bytes);
    const uint64_t ring_end = wait_ns(ring->producer_event(slot));
    CHECK(ring_end != 0 && start <= gpu_end && gpu_end <= ring_end && ring_end <= end);
    return {(gpu_end - start) / 1e6, (ring_end - gpu_end) / 1e6,
            (end - ring_end) / 1e6, (end - start) / 1e6};
}

// Independent FP64 Q6_K mode-0 matvec oracle over global layers 0..7.
std::vector<double> oracle_q6k_matvec(const Matrix& input, uint32_t H, uint32_t M, uint32_t seed) {
    CHECK(H == 256u && H % IKC_Q6_K_BLOCK_ELEMS == 0u);
    const size_t row_bytes = (size_t)(H / 256u) * IKC_Q6_K_BLOCK_BYTES;
    std::vector<uint8_t> row(row_bytes);
    std::vector<std::vector<double>> W(kLayers, std::vector<double>(size_t(H) * H));
    double vals[256];
    for (uint32_t gl = 0; gl < kLayers; ++gl) {
        for (uint32_t n = 0; n < H; ++n) {
            CHECK(ikc_q6_k_fill_row(row.data(), gl, H, seed ^ (n * 0x85EBCA6Bu)) == 1);
            for (uint32_t k = 0; k < H; ++k) {
                if (k % 256u == 0u) ggml_q6k_decode_block_indep(row.data() + (k / 256u) * IKC_Q6_K_BLOCK_BYTES, vals);
                W[gl][size_t(n) * H + k] = vals[k % 256u];
            }
        }
    }
    std::vector<double> x(input.begin(), input.end()), y(input.size());
    for (uint32_t gl = 0; gl < kLayers; ++gl) {
        for (uint32_t m = 0; m < M; ++m) {
            for (uint32_t n = 0; n < H; ++n) {
                double sum = 0.0;
                for (uint32_t k = 0; k < H; ++k) sum += W[gl][size_t(n) * H + k] * x[size_t(m) * H + k];
                y[size_t(m) * H + n] = sum;
            }
        }
        x.swap(y);
    }
    return x;
}

struct MatvecCaseResult {
    uint32_t H = kHidden, M = 4, seed = 0;
    float input_scale = 1.0f;
    ErrorStat fp64, fp32;
    std::array<TimingStat, 4> timings{};
    bool split_verified = false, compared = false, byte_exact = false;
    bool timed = false, cancel_ok = false, teardown_ok = false;

    bool pass() const {
        return split_verified && compared && byte_exact && timed && cancel_ok && teardown_ok &&
               fp64.ok() && fp32.ok();
    }
};

struct TfCaseResult {
    uint32_t layout = 0, kv_dtype = 0, seed = 0;
    ErrorStat worst_fp64{0.0, 0.0, kTfRelTol, kTfAbsTol};
    std::vector<ErrorStat> step_errors;
    ErrorStat kv_equiv{0.0, 0.0, kKvEquivRelTol, kKvEquivAbsTol};
    bool split_verified = false, fp64_checked = false, kv_equiv_checked = false;
    bool rollback_ok = false, timed = false, teardown_ok = false;
    double prefill_ms = 0, decode_ms_per_step_median = 0;
    double stage0_gpu_ms = 0, boundary_ring_ms = 0, stage1_cpu_ms = 0;

    bool pass() const {
        if (!split_verified || !fp64_checked || !worst_fp64.ok() || !kv_equiv_checked ||
            !kv_equiv.ok() || !rollback_ok || !timed || !teardown_ok) return false;
        for (const auto& e : step_errors) if (!e.ok()) return false;
        return !step_errors.empty();
    }
};

struct Report {
    std::string device;
    uint64_t vram = 0;
    bool golden_q6k_pass = false;
    double golden_q6k_max_abs_err = 0;
    bool unmatched_pin_endpoint_pass = false;
    bool negative_checks_pass = false;
    MatvecCaseResult q6k_matvec_case;
    std::array<TfCaseResult, 2> transformer_cases;
    bool cancel_pass = false;
    bool teardown_pass = false;
    bool unloaded = false;

    bool pass() const {
        return !device.empty() && vram > 0 && golden_q6k_pass && unmatched_pin_endpoint_pass &&
               negative_checks_pass && q6k_matvec_case.pass() &&
               transformer_cases[0].pass() && transformer_cases[1].pass() &&
               cancel_pass && teardown_pass && unloaded;
    }

    std::string json() const {
        std::ostringstream file;
        file.imbue(std::locale::classic());
        file << std::boolalpha << std::setprecision(17);
        auto emit_err = [&](const ErrorStat& e, bool valid) {
            if (!valid) { file << "null"; return; }
            file << "{\"relative_L2\":" << fin(e.relative_L2)
                 << ",\"max_abs_err\":" << fin(e.max_abs_err)
                 << ",\"rel_L2_tol\":" << fin(e.rel_tol)
                 << ",\"max_abs_tol\":" << fin(e.abs_tol)
                 << ",\"pass\":" << e.ok() << '}';
        };

        const auto& m = q6k_matvec_case;
        file << "{\"device_name\":" << json_quote(device) << ",\"vram_bytes\":" << vram
             << ",\"golden_q6k_pass\":" << golden_q6k_pass
             << ",\"golden_q6k_max_abs_err\":" << fin(golden_q6k_max_abs_err)
             << ",\"unmatched_pin_endpoint_pass\":" << unmatched_pin_endpoint_pass
             << ",\"negative_checks_pass\":" << negative_checks_pass
             << ",\"q6k_matvec_case\":{\"mode\":0,\"layout\":" << ARCANE_IKC_LAYOUT_Q6_K_PACKED
             << ",\"H\":" << m.H << ",\"M\":" << m.M << ",\"N_layers\":" << kLayers
             << ",\"seed\":" << m.seed << ",\"input_scale\":" << fin(double(m.input_scale))
             << ",\"split\":[5,3],\"split_verified\":" << m.split_verified
             << ",\"warmups\":" << kWarmups << ",\"iterations\":" << kIterations
             << ",\"fp64_oracle\":";
        emit_err(m.fp64, m.compared);
        file << ",\"monolithic_cpu_fp32\":";
        emit_err(m.fp32, m.compared);
        file << ",\"fp32_byte_exact\":" << m.byte_exact
             << ",\"byte_exact\":" << m.byte_exact
             << ",\"cancel_pass\":" << m.cancel_ok
             << ",\"teardown_pass\":" << m.teardown_ok
             << ",\"timings\":";
        if (m.timed) {
            static const char* const names[4] = {
                "stage0_gpu_ms", "boundary_ring_ms", "stage1_cpu_ms", "total_ms"
            };
            file << '{';
            for (size_t i = 0; i < 4; ++i) {
                if (i) file << ',';
                file << '"' << names[i] << "\":{\"median\":" << fin(m.timings[i].median)
                     << ",\"mean\":" << fin(m.timings[i].mean) << '}';
            }
            file << '}';
        } else file << "null";
        file << ",\"pass\":" << m.pass() << "},\"transformer_cases\":[";

        for (size_t c = 0; c < transformer_cases.size(); ++c) {
            if (c) file << ',';
            const auto& r = transformer_cases[c];
            file << "{\"mode\":1,\"layout\":" << r.layout
                 << ",\"kv_dtype\":" << r.kv_dtype
                 << ",\"kv_dtype_name\":" << json_quote(r.kv_dtype == ARC_DT_BF16 ? "BF16" : "FP16")
                 << ",\"H\":" << kHidden << ",\"head_dim\":" << kHeadDim
                 << ",\"n_heads\":" << kNHeads << ",\"kv_heads\":" << kKvHeads
                 << ",\"slots\":" << kSlots << ",\"kv_tokens\":" << kKvTokens
                 << ",\"max_rows\":" << kMaxRows << ",\"N_layers\":" << kLayers
                 << ",\"seed\":" << r.seed << ",\"split\":[5,3]"
                 << ",\"split_verified\":" << r.split_verified
                 << ",\"prefill_ms\":" << fin(r.prefill_ms)
                 << ",\"decode_ms_per_step_median\":" << fin(r.decode_ms_per_step_median)
                 << ",\"stage0_gpu_ms\":" << fin(r.stage0_gpu_ms)
                 << ",\"boundary_ring_ms\":" << fin(r.boundary_ring_ms)
                 << ",\"stage1_cpu_ms\":" << fin(r.stage1_cpu_ms)
                 << ",\"timings\":{\"prefill_ms\":" << fin(r.prefill_ms)
                 << ",\"decode_ms_per_step_median\":" << fin(r.decode_ms_per_step_median)
                 << ",\"stage0_gpu_ms\":" << fin(r.stage0_gpu_ms)
                 << ",\"boundary_ring_ms\":" << fin(r.boundary_ring_ms)
                 << ",\"stage1_cpu_ms\":" << fin(r.stage1_cpu_ms) << '}'
                 << ",\"fp64_oracle\":";
            emit_err(r.worst_fp64, r.fp64_checked);
            file << ",\"steps_vs_fp64\":[";
            for (size_t i = 0; i < r.step_errors.size(); ++i) {
                if (i) file << ',';
                emit_err(r.step_errors[i], true);
            }
            file << "],\"prefill_vs_decode_kv_equivalence\":";
            emit_err(r.kv_equiv, r.kv_equiv_checked);
            file << ",\"kv_snapshot_rollback_pass\":" << r.rollback_ok
                 << ",\"teardown_pass\":" << r.teardown_ok
                 << ",\"pass\":" << r.pass() << '}';
        }
        file << "],\"cancel_pass\":" << cancel_pass
             << ",\"teardown_pass\":" << teardown_pass
             << ",\"unloaded\":" << unloaded << ",\"pass\":" << pass() << "}\n";
        return file.str();
    }
};

void init_pipeline(HybridPipelineExecutor& exec, PluginRegistry& registry,
                   const ModelProfile& model, uint32_t kv_dtype, uint32_t max_rows,
                   const Manifest& manifest, TfCaseResult* tf_flags, MatvecCaseResult* mv_flags) {
    PlannerConfig cfg;
    cfg.allow_fewer_stages = false;
    cfg.activation_elem_bytes = sizeof(float);
    std::string error;
    CHECK(exec.initialize(registry, model, cfg,
        [&](size_t, const StagePlan&, ArcStageDesc& d) {
            d.max_rows = max_rows;
            d.kv_heads = kKvHeads;
            d.head_dim = kHeadDim;
            d.slots = kSlots;
            d.kv_tokens = kKvTokens;
            d.kv_dtype = kv_dtype;
            d.wire_dtype = ARC_DT_FP32;
            d.weight_manifest = &manifest;
            d.weight_manifest_bytes = sizeof(Manifest);
        }, &error));
    (void)error;
    const auto& plan = exec.plan_result().stages;
    CHECK(plan.size() == 2 && plan[0].device_idx == 0 && plan[1].device_idx == 1);
    CHECK(plan[0].vendor == ARCANE_VENDOR_INTEL_L0 && plan[1].vendor == ARCANE_VENDOR_MOCK);
    CHECK(plan[0].layer_begin == 0 && plan[0].layer_end == kStage1Begin);
    CHECK(plan[1].layer_begin == kStage1Begin && plan[1].layer_end == kLayers);
    CHECK(plan[0].boundary_activation_bytes_per_tok == kHidden * sizeof(float));
    CHECK(exec.boundary_ring_count() == 1);
    const auto* ring = exec.boundary_ring(0);
    CHECK(ring && ring->initialized() && ring->uses_plugin_pinned_memory());
    CHECK(ring->slot_data(0) != ring->slot_data(1) && ring->capacity() >= kMaxRows * kHidden * sizeof(float));
    if (tf_flags) tf_flags->split_verified = true;
    if (mv_flags) mv_flags->split_verified = true;
}

void run_matvec_case(PluginRegistry& registry, WaitTime wait_ns, MatvecCaseResult& result,
                     bool& cancel_ok_out, bool& release_ok_out) {
    result.H = kHidden;
    result.M = 4;
    result.seed = 0x2C6B70A1u;
    const uint32_t H = result.H, M = result.M;
    const Manifest manifest = make_manifest(result.seed, ARCANE_IKC_LAYOUT_Q6_K_PACKED, 0u);

    // Unscaled smooth signal, scaled by an exact power of two so the 8-layer
    // output is O(1). Mode 0 is linear so scale is exact in both domains.
    Matrix raw(size_t(H) * M);
    for (size_t i = 0; i < raw.size(); ++i)
        raw[i] = static_cast<float>(std::sin(i * 0.17) + 0.25 * std::cos(i * 0.023));
    const auto raw_golden = oracle_q6k_matvec(raw, H, M, result.seed);
    double rms2 = 0.0;
    for (double v : raw_golden) rms2 += v * v;
    const double rms_raw = std::sqrt(rms2 / double(raw_golden.size()));
    CHECK(std::isfinite(rms_raw) && rms_raw > 0.0);
    const int exp2 = -int(std::lrint(std::log2(rms_raw)));
    result.input_scale = std::ldexp(1.0f, exp2);  // exact power of two in binary32

    Matrix input(size_t(H) * M);
    for (size_t i = 0; i < input.size(); ++i) input[i] = result.input_scale * raw[i];
    const auto golden = oracle_q6k_matvec(input, H, M, result.seed);
    double g2 = 0.0;
    for (double v : golden) g2 += v * v;
    const double grms = std::sqrt(g2 / double(golden.size()));
    CHECK(grms > 0.25 && grms < 4.0);  // output is O(1)

    bool mono_ok = false;
    const Matrix cpu = monolithic_cpu(*registry.table(1), input, H, M, 0u, kLayers, manifest, mono_ok);
    CHECK(mono_ok && cpu.size() == input.size());

    bool teardown_clean = false;
    {
        HybridPipelineExecutor exec;
        init_pipeline(exec, registry, make_model_profile(uint64_t(H) * (H / 256u) * IKC_Q6_K_BLOCK_BYTES),
                      ARC_DT_BF16, kMaxRows, manifest, nullptr, &result);
        const auto* ring = exec.boundary_ring(0);
        Matrix output(input.size(), 0.0f);
        uint64_t expected_seq = 1;

        double worst_rel = 0.0, worst_abs = 0.0;
        bool fp64_all = true, exact_all = true;
        std::array<std::vector<double>, 4> samples;
        for (size_t i = 0; i < kWarmups + kIterations; ++i) {
            const StepTiming st = run_timed_forward(exec, expected_seq, wait_ns, input, output, M);
            const ErrorStat e64 = compare_err(output, golden, kMatvecRelTol, kMatvecAbsTol);
            const auto eq32 = compare_err(output, std::vector<double>(cpu.begin(), cpu.end()),
                                          kMatvecRelTol, kMatvecAbsTol);
            const bool exact = std::memcmp(output.data(), cpu.data(), input.size() * sizeof(float)) == 0;
            worst_rel = std::max(worst_rel, e64.relative_L2);
            worst_abs = std::max(worst_abs, e64.max_abs_err);
            fp64_all = fp64_all && e64.ok();
            exact_all = exact_all && exact;
            CHECK(e64.ok() && eq32.ok() && exact);
            if (i >= kWarmups) {
                samples[0].push_back(st.gpu_ms);
                samples[1].push_back(st.ring_ms);
                samples[2].push_back(st.cpu_ms);
                samples[3].push_back(st.total_ms);
            }
        }
        result.fp64 = {worst_rel, worst_abs, kMatvecRelTol, kMatvecAbsTol};
        result.fp32 = {0.0, 0.0, kMatvecRelTol, kMatvecAbsTol};
        result.compared = true;
        result.byte_exact = exact_all && std::memcmp(output.data(), cpu.data(), input.size() * sizeof(float)) == 0;
        result.timed = true;
        for (size_t t = 0; t < 4; ++t) {
            result.timings[t] = {median_of(samples[t]), mean_of(samples[t])};
            CHECK(std::isfinite(result.timings[t].median) && std::isfinite(result.timings[t].mean));
        }
        std::fprintf(stderr, "Q6_K matvec H=%u M=%u input_scale=%g rel_L2=%.9g max_abs=%.9g byte_exact=1\n",
                     H, M, double(result.input_scale), result.fp64.relative_L2, result.fp64.max_abs_err);
        (void)ring;

        // Atomic cancel checks: (a) pre-cancelled flag rejected before submission,
        // (b) progress-callback atomic store cancels after stage 0 and before ring D2H,
        //     then snapshot restore + clean run recovers to byte-exact monolithic CPU.
        bool cok = true;
        auto creq = [&](bool cond) { if (!cond) cok = false; };
        std::atomic<bool> cancel{true};
        std::fill(output.begin(), output.end(), -99.0f);
        {
            arcane_activation_desc_t in{}, out{};
            const size_t bytes = input.size() * sizeof(float);
            in.data = input.data(); in.size_bytes = bytes; in.rows = M; in.cols = H; in.dtype = ARC_DT_FP32;
            out.data = output.data(); out.size_bytes = bytes; out.rows = M; out.cols = H; out.dtype = ARC_DT_FP32;
            creq(exec.run_forward(in, out, &cancel) == ARC_TIMEOUT);
            creq(cancel.load(std::memory_order_acquire));
            creq(exec.completed_stages() == 0 && exec.last_failed_stage() < 0);
            creq(std::all_of(output.begin(), output.end(), [](float v) { return v == -99.0f; }));
        }
        cancel.store(false, std::memory_order_release);

        Snapshots saved, restored;
        creq(exec.save_kv_snapshots(saved) == ARC_OK && saved.size() == 2);
        exec.set_progress_callback([&](size_t s) {
            if (s == 0u) cancel.store(true, std::memory_order_release);
        });
        std::fill(output.begin(), output.end(), -99.0f);
        {
            arcane_activation_desc_t in{}, out{};
            const size_t bytes = input.size() * sizeof(float);
            in.data = input.data(); in.size_bytes = bytes; in.rows = M; in.cols = H; in.dtype = ARC_DT_FP32;
            out.data = output.data(); out.size_bytes = bytes; out.rows = M; out.cols = H; out.dtype = ARC_DT_FP32;
            creq(exec.run_forward(in, out, &cancel) == ARC_TIMEOUT);
            ++expected_seq;  // run_forward consumed one sequence number
            creq(cancel.load(std::memory_order_acquire));
            creq(exec.completed_stages() == 1 && exec.last_failed_stage() == 0);
            creq(exec.last_error().find("cancelled") != std::string::npos);
            creq(std::all_of(output.begin(), output.end(), [](float v) { return v == -99.0f; }));
            creq(!ring->occupied(0) && !ring->occupied(1));
            creq(exec.save_kv_snapshots(restored) == ARC_INVALID && restored.empty());
        }
        exec.set_progress_callback({});
        creq(exec.restore_kv_snapshots(saved) == ARC_OK);
        cancel.store(false, std::memory_order_release);
        run_timed_forward(exec, expected_seq, wait_ns, input, output, M);
        creq(std::memcmp(output.data(), cpu.data(), input.size() * sizeof(float)) == 0);
        cancel_ok_out = cok;
        result.cancel_ok = cok;
        CHECK(cok);

        exec.teardown();
        teardown_clean = exec.last_status() == ARC_OK && exec.stage_count() == 0 && exec.boundary_ring_count() == 0;
        result.teardown_ok = teardown_clean;
        release_ok_out = teardown_clean && mono_ok;
    }
}

void run_transformer_case(PluginRegistry& registry, WaitTime wait_ns, TfCaseResult& result) {
    const uint32_t layout = result.layout, kv_dtype = result.kv_dtype;
    const uint32_t seed = result.seed;
    CHECK(layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED || layout == ARCANE_IKC_LAYOUT_Q6_K_PACKED);
    const Manifest manifest = make_manifest(seed, layout, IKC_STAGE_MODE_TRANSFORMER);
    const uint64_t row_blk_bytes = uint64_t(kHidden / 256u) *
        (layout == ARCANE_IKC_LAYOUT_Q4_K_PACKED ? IKC_Q4_K_BLOCK_BYTES : IKC_Q6_K_BLOCK_BYTES);
    const uint64_t layer_w_bytes = row_blk_bytes * (5u * kHidden + 2u * kKvDim);

    TfRefWeights rw;
    build_tf_ref_weights(rw, layout, kHidden, kHeadDim, kKvHeads, seed);
    TfRefState ref(rw, kv_dtype);

    // 8 deterministic token activation vectors shared by prefill and decode.
    Matrix tokens(size_t(kLayers) * kHidden);
    for (uint32_t t = 0; t < kLayers; ++t) {
        for (uint32_t c = 0; c < kHidden; ++c) {
            tokens[size_t(t) * kHidden + c] = static_cast<float>(
                0.6 * std::sin(double(t) * 0.37 + double(c) * 0.11) +
                0.4 * std::cos(double(t) * 0.19 - double(c) * 0.07));
        }
    }
    auto slice_tokens = [&](uint32_t start, uint32_t count) {
        return Matrix(tokens.begin() + size_t(start) * kHidden,
                      tokens.begin() + size_t(start + count) * kHidden);
    };
    auto ref_step = [&](Matrix in, uint32_t rows, uint32_t slot, uint64_t pos) {
        std::vector<double> xd(in.begin(), in.end());
        ref.forward(xd, rows, slot, pos);
        return xd;
    };

    auto fold_step = [&](TfCaseResult& r, const Matrix& actual, const std::vector<double>& expected) {
        const ErrorStat e = compare_err(actual, expected, kTfRelTol, kTfAbsTol);
        CHECK(e.ok());
        r.worst_fp64.relative_L2 = std::max(r.worst_fp64.relative_L2, e.relative_L2);
        r.worst_fp64.max_abs_err = std::max(r.worst_fp64.max_abs_err, e.max_abs_err);
        r.step_errors.push_back(e);
    };

    const uint64_t stage0_pool_bytes = uint64_t(kStage1Begin) * kSlots * kKvTokens * kKvDim * 4u;
    const uint64_t stage1_pool_bytes = uint64_t(kLayers - kStage1Begin) * kSlots * kKvTokens * kKvDim * 4u;

    bool teardown_clean = false;
    {
        HybridPipelineExecutor exec;
        init_pipeline(exec, registry, make_model_profile(layer_w_bytes), kv_dtype, kMaxRows,
                      manifest, &result, nullptr);

        // Prefill rows=4 pos=0 on slot=0 (timed).
        Matrix in4 = slice_tokens(0u, 4u), out4(in4.size(), 0.0f);
        exec.set_kv_position(0);
        exec.set_kv_slot(0);
        uint64_t expected_seq = 1;
        const StepTiming t_pre = run_timed_forward(exec, expected_seq, wait_ns, in4, out4, 4u);
        fold_step(result, out4, ref_step(in4, 4u, 0u, 0u));

        Matrix incremental(size_t(kLayers) * kHidden, 0.0f);
        std::copy(out4.begin(), out4.end(), incremental.begin());

        // Save BOTH stage KV pools via kv_snapshot_v1 right after pos=0..3 prefill.
        Snapshots snap_pre;
        CHECK(exec.save_kv_snapshots(snap_pre) == ARC_OK && snap_pre.size() == 2);
        CHECK(snap_pre[0].size() == stage0_pool_bytes && snap_pre[1].size() == stage1_pool_bytes);
        CHECK(std::any_of(snap_pre[0].begin(), snap_pre[0].end(), [](uint8_t b) { return b != 0; }));

        // 4 decode steps pos=4,5,6,7 on slot=0 (each timed and checked vs FP64).
        Matrix p4_first, p5_first;
        Snapshots snap_after5;
        std::vector<double> dec_total_ms;
        std::array<std::vector<double>, 3> seg_samples;
        for (uint32_t pos = 4u; pos <= 7u; ++pos) {
            Matrix in1 = slice_tokens(pos, 1u), out1(in1.size(), 0.0f);
            exec.set_kv_position(pos);
            exec.set_kv_slot(0);
            const StepTiming st = run_timed_forward(exec, expected_seq, wait_ns, in1, out1, 1u);
            fold_step(result, out1, ref_step(in1, 1u, 0u, pos));
            std::copy(out1.begin(), out1.end(), incremental.begin() + size_t(pos) * kHidden);
            dec_total_ms.push_back(st.total_ms);
            seg_samples[0].push_back(st.gpu_ms);
            seg_samples[1].push_back(st.ring_ms);
            seg_samples[2].push_back(st.cpu_ms);
            if (pos == 4u) p4_first = out1;
            if (pos == 5u) {
                p5_first = out1;
                CHECK(exec.save_kv_snapshots(snap_after5) == ARC_OK && snap_after5.size() == 2);
            }
        }

        // Bit-exact KV snapshot rollback: restore BOTH snapshots saved right after
        // prefill, re-run pos=4 and pos=5, compare outputs and KV pools bit-exactly.
        bool rb = true;
        auto rbreq = [&](bool cond) { if (!cond) rb = false; };
        rbreq(exec.restore_kv_snapshots(snap_pre) == ARC_OK);
        Matrix r4 = slice_tokens(4u, 1u), o4(r4.size(), 0.0f);
        exec.set_kv_position(4);
        exec.set_kv_slot(0);
        run_timed_forward(exec, expected_seq, wait_ns, r4, o4, 1u);
        rbreq(std::memcmp(o4.data(), p4_first.data(), kHidden * sizeof(float)) == 0);
        fold_step(result, o4, ref_step(r4, 1u, 0u, 4u));

        Matrix r5 = slice_tokens(5u, 1u), o5(r5.size(), 0.0f);
        exec.set_kv_position(5);
        exec.set_kv_slot(0);
        run_timed_forward(exec, expected_seq, wait_ns, r5, o5, 1u);
        rbreq(std::memcmp(o5.data(), p5_first.data(), kHidden * sizeof(float)) == 0);
        fold_step(result, o5, ref_step(r5, 1u, 0u, 5u));

        Snapshots snap_replay;
        rbreq(exec.save_kv_snapshots(snap_replay) == ARC_OK && snap_replay.size() == 2);
        if (snap_replay.size() == 2 && snap_after5.size() == 2) {
            for (size_t s = 0; s < 2; ++s) {
                rbreq(snap_replay[s].size() == snap_after5[s].size());
                if (snap_replay[s].size() == snap_after5[s].size()) {
                    rbreq(std::memcmp(snap_replay[s].data(), snap_after5[s].data(),
                                      snap_replay[s].size()) == 0);
                }
            }
        } else rb = false;
        result.rollback_ok = rb;
        CHECK(rb);

        // Prefill-vs-decode KV equivalence on slot=1: single rows=8 pos=0 causal
        // prefill vs incremental prefill(4)+4xdecode(1) outputs at positions 0..7.
        Matrix in8 = slice_tokens(0u, 8u), out8(in8.size(), 0.0f);
        exec.set_kv_position(0);
        exec.set_kv_slot(1);
        run_timed_forward(exec, expected_seq, wait_ns, in8, out8, 8u);
        result.kv_equiv = compare_err(out8, std::vector<double>(incremental.begin(), incremental.end()),
                                      kKvEquivRelTol, kKvEquivAbsTol);
        result.kv_equiv_checked = true;
        CHECK(result.kv_equiv.ok());
        // Also verify slot=1 prefill against the independent FP64 reference.
        fold_step(result, out8, ref_step(in8, 8u, 1u, 0u));
        result.fp64_checked = true;

        result.prefill_ms = t_pre.total_ms;
        result.decode_ms_per_step_median = median_of(dec_total_ms);
        result.stage0_gpu_ms = median_of(seg_samples[0]);
        result.boundary_ring_ms = median_of(seg_samples[1]);
        result.stage1_cpu_ms = median_of(seg_samples[2]);
        result.timed = std::isfinite(result.prefill_ms) && result.prefill_ms >= 0.0 &&
                       std::isfinite(result.decode_ms_per_step_median) &&
                       std::isfinite(result.stage0_gpu_ms) && std::isfinite(result.boundary_ring_ms) &&
                       std::isfinite(result.stage1_cpu_ms);

        std::fprintf(stderr,
                     "TF layout=%u kv=%s prefill+decode FP64 worst rel_L2=%.9g max_abs=%.9g; "
                     "prefill8-vs-incr rel_L2=%.9g max_abs=%.9g; rollback=%d; prefill_ms=%.3f dec_med_ms=%.3f\n",
                     layout, kv_dtype == ARC_DT_BF16 ? "BF16" : "FP16",
                     result.worst_fp64.relative_L2, result.worst_fp64.max_abs_err,
                     result.kv_equiv.relative_L2, result.kv_equiv.max_abs_err, (int)result.rollback_ok,
                     result.prefill_ms, result.decode_ms_per_step_median);

        exec.teardown();
        teardown_clean = exec.last_status() == ARC_OK && exec.stage_count() == 0 && exec.boundary_ring_count() == 0;
        result.teardown_ok = teardown_clean;
        CHECK(teardown_clean);
    }
}

void live(Report& report, char** argv) {
    CHECK(setenv("ARCANE_IKC_OPENCL_DEVICE_NAME", "B70", 1) == 0);
    report.golden_q6k_pass = run_golden_q6k(report.golden_q6k_max_abs_err);
    CHECK(report.golden_q6k_pass);

    bool manual_release_ok = true;
    {
        PluginRegistry registry;
        auto load = [&](const char* path) {
            std::string err;
            if (!registry.load_plugin(path, err))
                throw std::runtime_error("load_plugin failed: " + err);
        };
        load(argv[1]);
        load(argv[2]);
        CHECK(registry.backend_id(0) == "ikc_opencl" && registry.backend_id(1) == "ref_ikc_cpu");

        std::string perr;
        auto devices = registry.probe_devices(perr);
        CHECK(perr.empty() && devices.size() == 2);
        CHECK(devices[0].plugin_index == 0 && devices[0].vendor == ARCANE_VENDOR_INTEL_L0);
        CHECK(devices[1].plugin_index == 1 && devices[1].vendor == ARCANE_VENDOR_MOCK);

        // Requirement 1: layout mask advertised on BOTH plugins (enumeration + query_capabilities).
        const uint64_t want_layouts = ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q8_0_PLANAR_V0) |
                                      ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q4_K_PACKED) |
                                      ARCANE_IKC_LAYOUT_BIT(ARCANE_IKC_LAYOUT_Q6_K_PACKED);
        for (size_t i = 0; i < devices.size(); ++i) {
            CHECK((devices[i].supported_layouts_mask & want_layouts) == want_layouts);
            CHECK(devices[i].info.capability_flags & ARCANE_CAP_KV_SNAPSHOT);
            CHECK(check_layout_caps(*registry.table(i)));
        }

        const std::string name = devices[0].info.name ? devices[0].info.name : "";
        CHECK(name.find("Arc") != std::string::npos && name.find("Pro B70") != std::string::npos);
        report.device = name;
        report.vram = devices[0].info.vram_total;
        CHECK(report.vram > 0);

        auto wait_ns = reinterpret_cast<WaitTime>(detail::find_library_symbol(
            devices[0].library->handle, "arcane_ikc_opencl_event_wait_ns"));
        CHECK(wait_ns != nullptr);

        // Requirement 3: run BEFORE any executor allocates host pins so
        // pin + bytes is guaranteed not to coincide with an adjacent pin base.
        const bool pin_ocl = check_unmatched_pin_endpoint(*registry.table(0));
        const bool pin_cpu = check_unmatched_pin_endpoint(*registry.table(1));
        report.unmatched_pin_endpoint_pass = pin_ocl && pin_cpu;
        std::fprintf(stderr, "unmatched_pin_endpoint_pass: OpenCL=%d CPU=%d\n", (int)pin_ocl, (int)pin_cpu);
        CHECK(report.unmatched_pin_endpoint_pass);

        // Requirement 7: negative checks on BOTH plugins.
        const bool neg_ocl = run_negative_checks(*registry.table(0));
        const bool neg_cpu = run_negative_checks(*registry.table(1));
        report.negative_checks_pass = neg_ocl && neg_cpu;
        std::fprintf(stderr, "negative_checks_pass: OpenCL=%d CPU=%d\n", (int)neg_ocl, (int)neg_cpu);
        CHECK(report.negative_checks_pass);

        // Requirement 4: Case 1 Q6_K matvec (includes atomic cancel + teardown).
        bool mv_cancel = false, mv_release = false;
        run_matvec_case(registry, wait_ns, report.q6k_matvec_case, mv_cancel, mv_release);
        report.cancel_pass = mv_cancel;
        CHECK(report.q6k_matvec_case.pass());
        manual_release_ok = manual_release_ok && mv_release && mv_cancel;

        // Requirements 5 & 6: Transformer mode Q4_K/BF16 and Q6_K/FP16.
        report.transformer_cases[0].layout = ARCANE_IKC_LAYOUT_Q4_K_PACKED;
        report.transformer_cases[0].kv_dtype = ARC_DT_BF16;
        report.transformer_cases[0].seed = 0x2C4B4B31u;
        run_transformer_case(registry, wait_ns, report.transformer_cases[0]);
        CHECK(report.transformer_cases[0].pass());

        report.transformer_cases[1].layout = ARCANE_IKC_LAYOUT_Q6_K_PACKED;
        report.transformer_cases[1].kv_dtype = ARC_DT_FP16;
        report.transformer_cases[1].seed = 0x2C6B3651u;
        run_transformer_case(registry, wait_ns, report.transformer_cases[1]);
        CHECK(report.transformer_cases[1].pass());

        report.teardown_pass = manual_release_ok && report.q6k_matvec_case.teardown_ok &&
                               report.transformer_cases[0].teardown_ok &&
                               report.transformer_cases[1].teardown_ok;
        CHECK(report.teardown_pass);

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
        std::fputs("usage: test_hybrid_transformer_b70_opencl_live <libikc_opencl.so> <libref_ikc_cpu.so> [json]\n", stderr);
        return 2;
    }
    Report report;
    try {
        live(report, argv);
    } catch (const std::exception& e) {
        std::fprintf(stderr, "Live Hybrid 2C check failed: %s\n", e.what());
    } catch (...) {
        std::fputs("Live Hybrid 2C check failed (unknown exception)\n", stderr);
    }
    const std::string text = report.json();
    std::fputs(text.c_str(), stdout);
    std::fflush(stdout);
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
    std::fputs("PASS Hybrid 2C B70 OpenCL + CPU Q6_K matvec and Q4_K/Q6_K KV Transformers\n", stderr);
    return 0;
}
