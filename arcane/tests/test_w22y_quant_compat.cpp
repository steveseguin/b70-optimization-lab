// test_w22y_quant_compat.cpp — Wave-22Y Track B: GGML quant-format compatibility of the shared row decoders, the
// embedding lookup, launch_gemm / launch_moe_ffn and the DeepSeek-V4.1 graph's load predicates.
// Built and run by test_w22y_quant_compat.py.
//
// Host (-DB70_SHARED_HOST_ONLY; g++ -O2 and ASan/UBSan, no GPU):
//   E8M0   ggml_elem::e8m0_half for all 256 E8M0 bytes == ggml_e8m0_to_fp32_half == dsv41_mxfp4::e8m0_to_fp32_half.
//   DEQ    dequant_row (gguf.hpp) bit for bit against a literal transcription of llama.cpp b12588
//          ggml-quants.c dequantize_row_* (NaN matched as NaN): MXFP4 (every E8M0 byte x every qs byte, also
//          == dsv41_mxfp4::dequant_row_mxfp4), MXFP8 (every E8M0 byte x every E4M3 code), Q5_0 (also
//          == dequant_q5_0_elem_cpu), Q2_K, Q3_K, IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS and IQ3_S on random
//          blocks with finite and raw (any FP16 pattern) scales; partial blocks and null buffers are rejected.
//          The grid tables both sides read are compared with ggml-common.h by the .py.
//   EMBED  is_embed_lookup_supported is exactly the 21 Wave-22Y types and each decodes on the host;
//          embed_lookup_needs_lut is exactly the 7 IQ1-IQ3 types.
//   DSV41  the graph's own type_name / dense_type_native / dense_type_ok / dense_stays_raw_in_xmx /
//          expert_type_native / expert_type_ok (extracted verbatim by the .py, -DW22Y_DSV41_PRED=<file>): the
//          Wave-22Y sets, the Stage 3 native sets unchanged, type_name == ggml_type_name.
// GPU (-DTEST_GPU_MODE, JIT spir64 on one masked card: physical Card 4 or 5):
//   EMBED  launch_embed_lookup for the 21 types (device ids with a negative id, and inline ids) memcmp=0 against
//          dequant_row; the MXFP4 table covers every E8M0 byte.
//   GEMM   launch_gemm at M = 1, 4, 8, 64 on Q4_K, Q5_K, Q6_K, Q8_0, Q5_0, IQ4_XS, IQ4_NL, IQ3_S, MXFP4, BF16 against a
//          double CPU reference over the dequant_row weights (|err| <= tol * sum |w x|), and in VerifyScope each
//          M = 6 row memcmp=0 against the same row run at M = 1.
//   MOE    launch_moe_ffn SwiGLU and GeGLU, exact_fp32 true (Lossless) and false, M = 1, 6, 64, same types.
#if !defined(TEST_GPU_MODE) && !defined(W22Y_SYNTAX_LIGHT)
#ifndef B70_SHARED_HOST_ONLY
#define B70_SHARED_HOST_ONLY 1
#endif
#endif
#include "gemv_plan_runtime.hpp"
#include "gguf.hpp"
#include "xe2_gemv.hpp"
#include "kernels/quant/xe2_dsv41_mxfp4.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#ifdef W22Y_DSV41_PRED
namespace dsv41_pred {
using namespace b70;
#include W22Y_DSV41_PRED
}  // namespace dsv41_pred
#endif

namespace {
using namespace b70;

int g_checks = 0;
size_t g_values = 0;

void check(bool ok, const std::string& what) {
    ++g_checks;
    if (!ok) throw std::runtime_error("check failed: " + what);
}

// Per-element / per-type-id condition inside one counted check.
void require(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error("check failed: " + what);
}

uint32_t bits(float v) { return std::bit_cast<uint32_t>(v); }

// Bit-identical, with any NaN matching any NaN (NaN payload / sign propagation is not a format property).
bool same(float a, float b) {
    if (std::isnan(a) || std::isnan(b)) return std::isnan(a) && std::isnan(b);
    return bits(a) == bits(b);
}

uint64_t g_rng = 0x9E3779B97F4A7C15ull;
uint32_t rnd() {
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return uint32_t(g_rng >> 16);
}
float unit() { return float(int(rnd() % 2001) - 1000) / 1000.0f; }

// =====================================================================================================================
// The reference: llama.cpp b12588 ggml-quants.c dequantize_row_* and ggml-impl.h, transcribed literally (structs
// loaded with memcpy so odd block offsets stay legal). Grid / sign tables are gguf.hpp's, checked by the .py.
// =====================================================================================================================
namespace ref {
using iquant_detail::iq1s_grid;
using iquant_detail::iq2s_grid;
using iquant_detail::iq2xs_grid;
using iquant_detail::iq2xxs_grid;
using iquant_detail::iq3s_grid;
using iquant_detail::iq3xxs_grid;
using iquant_detail::ksigns_iq2xs;
constexpr uint8_t kmask_iq2xs[8] = {1, 2, 4, 8, 16, 32, 64, 128};
constexpr int8_t kvalues_mxfp4[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
constexpr int QK_K = 256;
constexpr float IQ1S_DELTA = 0.125f;

float fp16(uint16_t h) { return static_cast<float>(std::bit_cast<_Float16>(h)); }

float e8m0_to_fp32(uint8_t x) {
    uint32_t b = x == 0 ? 0x00400000u : uint32_t(x) << 23;
    float r;
    std::memcpy(&r, &b, sizeof r);
    return r;
}
float e8m0_to_fp32_half(uint8_t x) {
    uint32_t b = x < 2 ? 0x00200000u << x : uint32_t(x - 1) << 23;
    float r;
    std::memcpy(&r, &b, sizeof r);
    return r;
}
float e4m3_to_fp32(uint8_t x) {
    const int sign = x & 0x80, exp = (x >> 3) & 0xF, man = x & 0x7;
    float v;
    if (exp == 0xF && man == 0x7) v = NAN;
    else if (exp == 0) v = std::ldexp(float(man), -9);
    else v = std::ldexp(float(8 + man), exp - 10);
    return sign ? -v : v;
}

struct block_mxfp4 { uint8_t e; uint8_t qs[16]; };
struct block_mxfp8 { uint8_t e; uint8_t qs[32]; };
struct block_q5_0 { uint16_t d; uint8_t qh[4]; uint8_t qs[16]; };
struct block_q2_K { uint8_t scales[16]; uint8_t qs[64]; uint16_t d; uint16_t dmin; };
struct block_q3_K { uint8_t hmask[32]; uint8_t qs[64]; uint8_t scales[12]; uint16_t d; };
struct block_iq2_xxs { uint16_t d; uint16_t qs[32]; };
struct block_iq2_xs { uint16_t d; uint16_t qs[32]; uint8_t scales[8]; };
struct block_iq2_s { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t scales[8]; };
struct block_iq3_xxs { uint16_t d; uint8_t qs[96]; };
struct block_iq3_s { uint16_t d; uint8_t qs[64]; uint8_t qh[8]; uint8_t signs[32]; uint8_t scales[4]; };
struct block_iq1_s { uint16_t d; uint8_t qs[32]; uint16_t qh[8]; };
struct block_iq1_m { uint8_t qs[32]; uint8_t qh[16]; uint8_t scales[8]; };
static_assert(sizeof(block_mxfp4) == 17 && sizeof(block_mxfp8) == 33 && sizeof(block_q5_0) == 22);
static_assert(sizeof(block_q2_K) == 84 && sizeof(block_q3_K) == 110 && sizeof(block_iq2_xxs) == 66);
static_assert(sizeof(block_iq2_xs) == 74 && sizeof(block_iq2_s) == 82 && sizeof(block_iq3_xxs) == 98);
static_assert(sizeof(block_iq3_s) == 110 && sizeof(block_iq1_s) == 50 && sizeof(block_iq1_m) == 56);

template<class B>
B load(const uint8_t* src, int64_t i) {
    B b;
    std::memcpy(&b, src + size_t(i) * sizeof(B), sizeof(B));
    return b;
}

void mxfp4(const uint8_t* src, float* y, int64_t k) {
    const int qk = 32;
    const int nb = int(k / qk);
    for (int i = 0; i < nb; i++) {
        const auto x = load<block_mxfp4>(src, i);
        const float d = e8m0_to_fp32_half(x.e);
        for (int j = 0; j < qk / 2; ++j) {
            const int8_t x0 = kvalues_mxfp4[x.qs[j] & 0x0F];
            const int8_t x1 = kvalues_mxfp4[x.qs[j] >> 4];
            y[i * qk + j + 0] = x0 * d;
            y[i * qk + j + qk / 2] = x1 * d;
        }
    }
}

void mxfp8(const uint8_t* src, float* y, int64_t k) {
    const int qk = 32;
    const int64_t nb = k / qk;
    for (int64_t i = 0; i < nb; i++) {
        const auto x = load<block_mxfp8>(src, i);
        const float d = x.e == 0xFF ? NAN : e8m0_to_fp32(x.e);
        for (int j = 0; j < qk; ++j) y[i * qk + j] = e4m3_to_fp32(x.qs[j]) * d;
    }
}

void q5_0(const uint8_t* src, float* y, int64_t k) {
    const int qk = 32;
    const int nb = int(k / qk);
    for (int i = 0; i < nb; i++) {
        const auto x = load<block_q5_0>(src, i);
        const float d = fp16(x.d);
        uint32_t qh;
        std::memcpy(&qh, x.qh, sizeof(qh));
        for (int j = 0; j < qk / 2; ++j) {
            const uint8_t xh_0 = ((qh >> (j + 0)) << 4) & 0x10;
            const uint8_t xh_1 = ((qh >> (j + 12))) & 0x10;
            const int32_t x0 = ((x.qs[j] & 0x0F) | xh_0) - 16;
            const int32_t x1 = ((x.qs[j] >> 4) | xh_1) - 16;
            y[i * qk + j + 0] = x0 * d;
            y[i * qk + j + qk / 2] = x1 * d;
        }
    }
}

void q2_K(const uint8_t* src, float* y, int64_t k) {
    const int nb = int(k / QK_K);
    for (int i = 0; i < nb; i++) {
        const auto x = load<block_q2_K>(src, i);
        const float d = fp16(x.d);
        const float min = fp16(x.dmin);
        const uint8_t* q = x.qs;
        int is = 0;
        float dl, ml;
        for (int n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = x.scales[is++];
                dl = d * (sc & 0xF);
                ml = min * (sc >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t)((q[l] >> shift) & 3)) - ml;
                sc = x.scales[is++];
                dl = d * (sc & 0xF);
                ml = min * (sc >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * ((int8_t)((q[l + 16] >> shift) & 3)) - ml;
                shift += 2;
            }
            q += 32;
        }
    }
}

void q3_K(const uint8_t* src, float* y, int64_t k) {
    const int nb = int(k / QK_K);
    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;
    uint32_t aux[4];
    int8_t scales[16];
    for (int i = 0; i < nb; i++) {
        const auto x = load<block_q3_K>(src, i);
        const float d_all = fp16(x.d);
        const uint8_t* q = x.qs;
        const uint8_t* hm = x.hmask;
        uint8_t m = 1;
        std::memcpy(aux, x.scales, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & kmask2) | (((tmp >> 4) & kmask1) << 4);
        aux[3] = ((aux[1] >> 4) & kmask2) | (((tmp >> 6) & kmask1) << 4);
        aux[0] = (aux[0] & kmask2) | (((tmp >> 0) & kmask1) << 4);
        aux[1] = (aux[1] & kmask2) | (((tmp >> 2) & kmask1) << 4);
        std::memcpy(scales, aux, sizeof scales);
        int is = 0;
        float dl;
        for (int n = 0; n < QK_K; n += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l)
                    *y++ = dl * ((int8_t)((q[l + 0] >> shift) & 3) - ((hm[l + 0] & m) ? 0 : 4));
                dl = d_all * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l)
                    *y++ = dl * ((int8_t)((q[l + 16] >> shift) & 3) - ((hm[l + 16] & m) ? 0 : 4));
                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
}

void iq2_xxs(const uint8_t* src, float* y, int64_t k) {
    const int64_t nb = k / QK_K;
    uint32_t aux32[2];
    const uint8_t* aux8 = (const uint8_t*)aux32;
    for (int i = 0; i < nb; i++) {
        const auto x = load<block_iq2_xxs>(src, i);
        const float d = fp16(x.d);
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            std::memcpy(aux32, x.qs + 4 * ib32, 2 * sizeof(uint32_t));
            const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = (const uint8_t*)(iq2xxs_grid + aux8[l]);
                const uint8_t signs = ksigns_iq2xs[(aux32[1] >> 7 * l) & 127];
                for (int j = 0; j < 8; ++j) y[j] = db * grid[j] * ((signs & kmask_iq2xs[j]) ? -1.f : 1.f);
                y += 8;
            }
        }
    }
}

void iq2_xs(const uint8_t* src, float* y, int64_t k) {
    const int64_t nb = k / QK_K;
    float db[2];
    for (int i = 0; i < nb; i++) {
        const auto x = load<block_iq2_xs>(src, i);
        const float d = fp16(x.d);
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            db[0] = d * (0.5f + (x.scales[ib32] & 0xf)) * 0.25f;
            db[1] = d * (0.5f + (x.scales[ib32] >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid = (const uint8_t*)(iq2xs_grid + (x.qs[4 * ib32 + l] & 511));
                const uint8_t signs = ksigns_iq2xs[x.qs[4 * ib32 + l] >> 9];
                for (int j = 0; j < 8; ++j) y[j] = db[l / 2] * grid[j] * ((signs & kmask_iq2xs[j]) ? -1.f : 1.f);
                y += 8;
            }
        }
    }
}

void iq2_s(const uint8_t* src, float* y, int64_t k) {
    const int64_t nb = k / QK_K;
    float db[2];
    for (int i = 0; i < nb; i++) {
        const auto x = load<block_iq2_s>(src, i);
        const float d = fp16(x.d);
        const uint8_t* qs = x.qs;
        const uint8_t* qh = x.qh;
        const uint8_t* signs = qs + QK_K / 8;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            db[0] = d * (0.5f + (x.scales[ib32] & 0xf)) * 0.25f;
            db[1] = d * (0.5f + (x.scales[ib32] >> 4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const float dl = db[l / 2];
                const uint8_t* grid = (const uint8_t*)(iq2s_grid + (qs[l] | ((qh[ib32] << (8 - 2 * l)) & 0x300)));
                for (int j = 0; j < 8; ++j) y[j] = dl * grid[j] * ((signs[l] & kmask_iq2xs[j]) ? -1.f : 1.f);
                y += 8;
            }
            qs += 4;
            signs += 4;
        }
    }
}

void iq3_xxs(const uint8_t* src, float* y, int64_t k) {
    const int64_t nb = k / QK_K;
    uint32_t aux32;
    for (int i = 0; i < nb; i++) {
        const auto x = load<block_iq3_xxs>(src, i);
        const float d = fp16(x.d);
        const uint8_t* qs = x.qs;
        const uint8_t* scales_and_signs = qs + QK_K / 4;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            std::memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(uint32_t));
            const float db = d * (0.5f + (aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = ksigns_iq2xs[(aux32 >> 7 * l) & 127];
                const uint8_t* grid1 = (const uint8_t*)(iq3xxs_grid + qs[2 * l + 0]);
                const uint8_t* grid2 = (const uint8_t*)(iq3xxs_grid + qs[2 * l + 1]);
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db * grid1[j] * ((signs & kmask_iq2xs[j + 0]) ? -1.f : 1.f);
                    y[j + 4] = db * grid2[j] * ((signs & kmask_iq2xs[j + 4]) ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8;
        }
    }
}

void iq3_s(const uint8_t* src, float* y, int64_t k) {
    const int64_t nb = k / QK_K;
    for (int i = 0; i < nb; i++) {
        const auto x = load<block_iq3_s>(src, i);
        const float d = fp16(x.d);
        const uint8_t* qs = x.qs;
        const uint8_t* qh = x.qh;
        const uint8_t* signs = x.signs;
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const float db1 = d * (1 + 2 * (x.scales[ib32 / 2] & 0xf));
            const float db2 = d * (1 + 2 * (x.scales[ib32 / 2] >> 4));
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid1 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 0] | ((qh[0] << (8 - 2 * l)) & 256)));
                const uint8_t* grid2 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 1] | ((qh[0] << (7 - 2 * l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db1 * grid1[j] * ((signs[l] & kmask_iq2xs[j + 0]) ? -1.f : 1.f);
                    y[j + 4] = db1 * grid2[j] * ((signs[l] & kmask_iq2xs[j + 4]) ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8;
            signs += 4;
            for (int l = 0; l < 4; ++l) {
                const uint8_t* grid1 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 0] | ((qh[1] << (8 - 2 * l)) & 256)));
                const uint8_t* grid2 = (const uint8_t*)(iq3s_grid + (qs[2 * l + 1] | ((qh[1] << (7 - 2 * l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db2 * grid1[j] * ((signs[l] & kmask_iq2xs[j + 0]) ? -1.f : 1.f);
                    y[j + 4] = db2 * grid2[j] * ((signs[l] & kmask_iq2xs[j + 4]) ? -1.f : 1.f);
                }
                y += 8;
            }
            qh += 2;
            qs += 8;
            signs += 4;
        }
    }
}

void iq1_s(const uint8_t* src, float* y, int64_t k) {
    const int64_t nb = k / QK_K;
    for (int i = 0; i < nb; i++) {
        const auto x = load<block_iq1_s>(src, i);
        const float d = fp16(x.d);
        const uint8_t* qs = x.qs;
        const uint16_t* qh = x.qh;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const float dl = d * (2 * ((qh[ib] >> 12) & 7) + 1);
            const float delta = (qh[ib] & 0x8000) ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 4; ++l) {
                const int8_t* grid = (const int8_t*)(iq1s_grid + (qs[l] | (((qh[ib] >> 3 * l) & 7) << 8)));
                for (int j = 0; j < 8; ++j) y[j] = dl * (grid[j] + delta);
                y += 8;
            }
            qs += 4;
        }
    }
}

void iq1_m(const uint8_t* src, float* y, int64_t k) {
    const int64_t nb = k / QK_K;
    float delta[4];
    uint16_t idx[4];
    for (int i = 0; i < nb; i++) {
        const auto x = load<block_iq1_m>(src, i);
        uint16_t sc[4];
        std::memcpy(sc, x.scales, sizeof sc);
        const uint16_t scale_u16 = uint16_t((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) |
                                            (sc[3] & 0xf000));
        const float d = fp16(scale_u16);
        const uint8_t* qs = x.qs;
        const uint8_t* qh = x.qh;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const float dl1 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 0)) & 0x7) + 1);
            const float dl2 = d * (2 * ((sc[ib / 2] >> (6 * (ib % 2) + 3)) & 0x7) + 1);
            idx[0] = uint16_t(qs[0] | ((qh[0] << 8) & 0x700));
            idx[1] = uint16_t(qs[1] | ((qh[0] << 4) & 0x700));
            idx[2] = uint16_t(qs[2] | ((qh[1] << 8) & 0x700));
            idx[3] = uint16_t(qs[3] | ((qh[1] << 4) & 0x700));
            delta[0] = (qh[0] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[1] = (qh[0] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[2] = (qh[1] & 0x08) ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[3] = (qh[1] & 0x80) ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 2; ++l) {
                const int8_t* grid = (const int8_t*)(iq1s_grid + idx[l]);
                for (int j = 0; j < 8; ++j) y[j] = dl1 * (grid[j] + delta[l]);
                y += 8;
            }
            for (int l = 2; l < 4; ++l) {
                const int8_t* grid = (const int8_t*)(iq1s_grid + idx[l]);
                for (int j = 0; j < 8; ++j) y[j] = dl2 * (grid[j] + delta[l]);
                y += 8;
            }
            qs += 4;
            qh += 2;
        }
    }
}
}  // namespace ref

// =====================================================================================================================
// Synthetic GGUF rows
// =====================================================================================================================
// A finite, normal FP16 scale (2^-9 .. 2^-8): products stay far from overflow and the FP16 / BF16 XMX paths.
uint16_t sane_f16() { return uint16_t(0x1800u + (rnd() & 0x7ffu)); }

void put16(uint8_t* p, uint16_t v) {
    p[0] = uint8_t(v);
    p[1] = uint8_t(v >> 8);
}

// Random block bytes; every FP16 / E8M0 scale field made finite unless raw (then any bit pattern, inf / NaN too).
void sanitize_block(uint32_t t, uint8_t* blk, bool raw) {
    if (raw) return;
    switch (t) {
        case GGML_Q8_0: case GGML_Q4_0: case GGML_Q5_0: case GGML_IQ4_NL: case GGML_IQ4_XS: case GGML_IQ1_S:
        case GGML_IQ2_XXS: case GGML_IQ2_XS: case GGML_IQ2_S: case GGML_IQ3_XXS: case GGML_IQ3_S:
            put16(blk, sane_f16());
            break;
        case GGML_Q4_K: case GGML_Q5_K:
            put16(blk, sane_f16());
            put16(blk + 2, sane_f16());
            break;
        case GGML_Q6_K: put16(blk + 208, sane_f16()); break;
        case GGML_Q2_K:
            put16(blk + 80, sane_f16());
            put16(blk + 82, sane_f16());
            break;
        case GGML_Q3_K: put16(blk + 108, sane_f16()); break;
        case GGML_IQ1_M: {   // the FP16 scale is the top nibble of the four uint16 sub-scale words
            const uint16_t d = sane_f16();
            for (int i = 0; i < 4; ++i) blk[48 + 2 * i + 1] = uint8_t((blk[48 + 2 * i + 1] & 0x0f) | (((d >> (4 * i)) & 15) << 4));
            break;
        }
        case GGML_MXFP4: blk[0] = uint8_t(119 + rnd() % 7); break;
        case GGML_MXFP8: blk[0] = uint8_t(120 + rnd() % 8); break;
        default: throw std::logic_error("sanitize_block: unexpected type");
    }
}

// rows x cols weights of type t in GGUF layout. raw_every: every raw_every-th block keeps a raw scale (0: none).
std::vector<uint8_t> make_rows(uint32_t t, int rows, int cols, int raw_every = 0) {
    const size_t rb = ggml_row_bytes(t, cols);
    std::vector<uint8_t> w(size_t(rows) * rb);
    if (t == GGML_F32 || t == GGML_F16 || t == GGML_BF16) {
        for (size_t i = 0; i < size_t(rows) * size_t(cols); ++i) {
            const float v = unit();
            if (t == GGML_F32) std::memcpy(w.data() + 4 * i, &v, 4);
            else if (t == GGML_F16) put16(w.data() + 2 * i, std::bit_cast<uint16_t>(static_cast<_Float16>(v)));
            else put16(w.data() + 2 * i, uint16_t(bits(v) >> 16));
        }
        return w;
    }
    for (auto& b : w) b = uint8_t(rnd());
    const size_t bb = ggml_block_bytes(t);
    if (!bb || w.size() % bb) throw std::logic_error("make_rows: block size");
    for (size_t off = 0, b = 0; off < w.size(); off += bb, ++b)
        sanitize_block(t, w.data() + off, raw_every > 0 && b % size_t(raw_every) == size_t(raw_every - 1));
    return w;
}

[[maybe_unused]] std::vector<float> deq(uint32_t t, const std::vector<uint8_t>& w, int rows, int cols) {
    std::vector<float> out(size_t(rows) * size_t(cols));
    const size_t rb = ggml_row_bytes(t, cols);
    for (int r = 0; r < rows; ++r) dequant_row(t, w.data() + size_t(r) * rb, out.data() + size_t(r) * cols, cols);
    return out;
}

template<class F>
bool rejects(F&& f) {
    try {
        f();
    } catch (const std::invalid_argument&) {
        return true;
    }
    return false;
}

// =====================================================================================================================
// Host
// =====================================================================================================================
using RefFn = void (*)(const uint8_t*, float*, int64_t);

void compare_rows(uint32_t t, RefFn reference, const std::vector<uint8_t>& w, int n, const char* what,
                  size_t* nans = nullptr) {
    std::vector<float> got(static_cast<size_t>(n)), want(static_cast<size_t>(n));
    dequant_row(t, w.data(), got.data(), n);
    reference(w.data(), want.data(), n);
    size_t nan = 0;
    for (int i = 0; i < n; ++i) {
        if (!same(got[size_t(i)], want[size_t(i)])) {
            char msg[256];
            std::snprintf(msg, sizeof msg, "%s %s element %d: dequant_row 0x%08x vs ggml 0x%08x", ggml_type_name(t), what,
                          i, bits(got[size_t(i)]), bits(want[size_t(i)]));
            require(false, msg);
        }
        nan += std::isnan(want[size_t(i)]);
    }
    g_values += size_t(n);
    if (nans) *nans += nan;
    check(true, std::string(ggml_type_name(t)) + " " + what);
}

void test_e8m0_mxfp4() {
    for (int e = 0; e < 256; ++e) {
        const uint8_t x = uint8_t(e);
        require(bits(ggml_elem::e8m0_half(x)) == bits(ref::e8m0_to_fp32_half(x)) &&
                    bits(ggml_elem::e8m0_half(x)) == bits(dsv41_mxfp4::e8m0_to_fp32_half(x)),
                "e8m0_half " + std::to_string(e));
    }
    check(true, "e8m0_half: all 256 E8M0 bytes");
    // Every E8M0 byte x every qs byte: 256 scales x 16 blocks of 16 qs bytes 16 s + j.
    std::vector<uint8_t> w(size_t(256) * 16 * 17);
    for (int e = 0; e < 256; ++e)
        for (int s = 0; s < 16; ++s) {
            uint8_t* blk = w.data() + (size_t(e) * 16 + size_t(s)) * 17;
            blk[0] = uint8_t(e);
            for (int j = 0; j < 16; ++j) blk[1 + j] = uint8_t(16 * s + j);
        }
    const int n = 256 * 16 * 32;
    compare_rows(GGML_MXFP4, ref::mxfp4, w, n, "every E8M0 x every qs byte");
    std::vector<float> a(static_cast<size_t>(n)), b(static_cast<size_t>(n));
    dequant_row(GGML_MXFP4, w.data(), a.data(), n);
    dsv41_mxfp4::dequant_row_mxfp4(w.data(), b.data(), n);
    check(std::memcmp(a.data(), b.data(), a.size() * sizeof(float)) == 0, "MXFP4 dequant_row == dsv41_mxfp4");
    std::printf("E8M0_PASS e8m0=256 (== ggml_e8m0_to_fp32_half == dsv41_mxfp4) MXFP4 values=%d memcmp=0 vs ggml and "
                "dsv41_mxfp4::dequant_row_mxfp4\n", n);
}

void test_mxfp8() {
    std::vector<uint8_t> w(size_t(256) * 8 * 33);
    for (int e = 0; e < 256; ++e)
        for (int s = 0; s < 8; ++s) {
            uint8_t* blk = w.data() + (size_t(e) * 8 + size_t(s)) * 33;
            blk[0] = uint8_t(e);
            for (int j = 0; j < 32; ++j) blk[1 + j] = uint8_t(32 * s + j);
        }
    const int n = 256 * 8 * 32;
    size_t nans = 0;
    compare_rows(GGML_MXFP8, ref::mxfp8, w, n, "every E8M0 x every E4M3 code", &nans);
    std::vector<float> got(static_cast<size_t>(n));
    dequant_row(GGML_MXFP8, w.data(), got.data(), n);
    for (int e = 0; e < 256; ++e)
        for (int q = 0; q < 256; ++q) {
            const float v = got[size_t(e) * 256 + size_t(q)];
            const std::string at = " e=" + std::to_string(e) + " q=" + std::to_string(q);
            if (e == 0xFF || (q & 0x7F) == 0x7F) require(std::isnan(v), "MXFP8 NaN" + at);
            else if (q == 0x00) require(bits(v) == 0u, "MXFP8 +0" + at);
            else if (q == 0x80) require(bits(v) == 0x80000000u, "MXFP8 -0" + at);
            else require(!std::isnan(v) && v != 0.0f, "MXFP8 non-NaN nonzero (inf above 2^127 * 448 / 2^8)" + at);
        }
    check(nans == 256u + 255u * 2u, "MXFP8 NaN count: E8M0 0xFF, and E4M3 S.1111.111 under every other scale");
    std::printf("MXFP8_PASS values=%d (every E8M0 x every E4M3 code) bit-exact vs ggml, NaN=%zu\n", n, nans);
}

void test_random_formats() {
    struct Fmt {
        uint32_t t;
        RefFn reference;
    };
    const Fmt fmts[] = {{GGML_Q5_0, ref::q5_0},       {GGML_Q2_K, ref::q2_K},       {GGML_Q3_K, ref::q3_K},
                        {GGML_IQ1_S, ref::iq1_s},     {GGML_IQ1_M, ref::iq1_m},     {GGML_IQ2_XXS, ref::iq2_xxs},
                        {GGML_IQ2_XS, ref::iq2_xs},   {GGML_IQ2_S, ref::iq2_s},     {GGML_IQ3_XXS, ref::iq3_xxs},
                        {GGML_IQ3_S, ref::iq3_s},     {GGML_MXFP4, ref::mxfp4},     {GGML_MXFP8, ref::mxfp8}};
    for (const Fmt& f : fmts) {
        const int qk = int(ggml_block_elems(f.t));
        const int n = qk * 2048;
        size_t nans = 0;
        const auto sane = make_rows(f.t, 1, n);
        compare_rows(f.t, f.reference, sane, n, "random blocks, finite scales", &nans);
        const auto raw = make_rows(f.t, 1, n, 2);   // every second block keeps a raw (any FP16 / E8M0) scale
        compare_rows(f.t, f.reference, raw, n, "random blocks, raw scales", &nans);
        // Rejections: a partial block and null buffers.
        std::vector<float> out(static_cast<size_t>(qk));
        check(rejects([&] { dequant_row(f.t, sane.data(), out.data(), qk / 2); }), "partial block rejected");
        check(rejects([&] { dequant_row(f.t, nullptr, out.data(), qk); }), "null src rejected");
        check(rejects([&] { dequant_row(f.t, sane.data(), nullptr, qk); }), "null dst rejected");
        if (f.t == GGML_Q5_0) {
            std::vector<float> row(static_cast<size_t>(n));
            dequant_row(GGML_Q5_0, raw.data(), row.data(), n);
            for (int i = 0; i < n; ++i)
                require(same(dequant_q5_0_elem_cpu(raw.data(), i), row[size_t(i)]),
                        "dequant_q5_0_elem_cpu == dequant_row at " + std::to_string(i));
            check(true, "dequant_q5_0_elem_cpu == dequant_row");
        }
        std::printf("DEQ %-8s blocks=%d x2 (finite + raw scales) bit-exact vs ggml dequantize_row_* NaN=%zu\n",
                    ggml_type_name(f.t), n / qk, nans);
    }
    std::vector<float> out(256);
    check(rejects([&] { dequant_row(GGML_IQ1_M, std::vector<uint8_t>(56).data(), out.data(), 256, nullptr); }),
          "IQ1_M needs iq1s_grid");
    std::puts("DEQ_PASS formats=12");
}

constexpr uint32_t kEmbedTypes[] = {GGML_Q4_0,   GGML_Q5_0,  GGML_Q8_0,    GGML_Q2_K,   GGML_Q3_K,  GGML_Q4_K,
                                    GGML_Q5_K,   GGML_Q6_K,  GGML_IQ1_S,   GGML_IQ1_M,  GGML_IQ2_XXS, GGML_IQ2_XS,
                                    GGML_IQ2_S,  GGML_IQ3_XXS, GGML_IQ3_S, GGML_IQ4_NL, GGML_IQ4_XS, GGML_MXFP4,
                                    GGML_F16,    GGML_BF16,  GGML_F32};
static_assert(std::size(kEmbedTypes) == 21);

bool in(uint32_t t, std::initializer_list<uint32_t> s) { return std::find(s.begin(), s.end(), t) != s.end(); }

void test_embed_host() {
    const std::set<uint32_t> want(std::begin(kEmbedTypes), std::end(kEmbedTypes));
    for (uint32_t t = 0; t < 2048; ++t) {
        require(is_embed_lookup_supported(t) == (want.count(t) != 0), "is_embed_lookup_supported " + std::to_string(t));
        require(embed_lookup_needs_lut(t) == in(t, {GGML_IQ1_S, GGML_IQ1_M, GGML_IQ2_XXS, GGML_IQ2_XS, GGML_IQ2_S,
                                                    GGML_IQ3_XXS, GGML_IQ3_S}),
                "embed_lookup_needs_lut " + std::to_string(t));
    }
    check(true, "is_embed_lookup_supported / embed_lookup_needs_lut over t = 0..2047");
    for (uint32_t t : kEmbedTypes) {   // every lookup type also has the host decoder the CPU side (PLE, tests) uses
        const auto w = make_rows(t, 1, 512);
        std::vector<float> out(512);
        dequant_row(t, w.data(), out.data(), 512);
        check(std::all_of(out.begin(), out.end(), [](float v) { return std::isfinite(v); }),
              std::string("host decode ") + ggml_type_name(t));
    }
    std::puts("EMBED_HOST_PASS types=21 lut_types=7 (t = 0..2047)");
}

#ifdef W22Y_DSV41_PRED
void test_dsv41_predicates() {
    namespace dp = dsv41_pred;
    const std::initializer_list<uint32_t> hits = {GGML_IQ1_S,  GGML_IQ1_M,   GGML_IQ2_XXS, GGML_IQ2_XS,
                                                  GGML_IQ2_S,  GGML_IQ3_XXS, GGML_Q2_K,    GGML_Q3_K};
    std::set<uint32_t> expert_native(hits.begin(), hits.end());
    expert_native.insert({GGML_IQ3_S, GGML_MXFP4});
    std::set<uint32_t> expert = expert_native;
    expert.insert({GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_Q8_0, GGML_IQ4_XS, GGML_IQ4_NL, GGML_BF16, GGML_F16, GGML_F32,
                   GGML_Q4_0, GGML_Q5_0});
    const std::set<uint32_t> dense_native = {GGML_Q8_0, GGML_Q6_K, GGML_Q5_K, GGML_BF16};
    const std::set<uint32_t> dense = {GGML_Q8_0, GGML_Q6_K, GGML_Q5_K, GGML_Q4_K, GGML_IQ4_XS, GGML_IQ4_NL, GGML_IQ3_S,
                                      GGML_MXFP4, GGML_BF16, GGML_F16, GGML_F32, GGML_Q4_0, GGML_Q5_0, GGML_Q2_K,
                                      GGML_Q3_K};
    const std::set<uint32_t> repacked = {GGML_Q8_0, GGML_Q8_0_P, GGML_Q5_K, GGML_Q6_K};
    for (uint32_t t = 0; t < 2048; ++t) {
        const std::string id = std::to_string(t);
        require(dp::dsv41_hits_iquant_supported(t) == in(t, hits), "hits " + id);
        require(dp::dense_type_native(t) == (dense_native.count(t) != 0), "dense_type_native " + id);
        require(dp::dense_type_ok(t) == (dense.count(t) != 0), "dense_type_ok " + id);
        require(dp::dense_stays_raw_in_xmx(t) == (repacked.count(t) == 0), "dense_stays_raw_in_xmx " + id);
        require(dp::expert_type_native(t) == (expert_native.count(t) != 0), "expert_type_native " + id);
        require(dp::expert_type_ok(t) == (expert.count(t) != 0), "expert_type_ok " + id);
        require(std::strcmp(dp::type_name(t), ggml_type_name(t)) == 0 && std::strcmp(dp::type_name(t), "other") != 0,
                "type_name " + id);
    }
    check(true, "DeepSeek predicates over t = 0..2047");
    for (uint32_t t : dense) {   // every accepted dense / expert type has a host decoder (the gates' CPU reference)
        const auto w = make_rows(t, 1, 256);
        std::vector<float> out(256);
        dequant_row(t, w.data(), out.data(), 256);
    }
    std::printf("DSV41_PRED_PASS types=0..2047 dense_ok=%zu (native %zu) expert_ok=%zu (native %zu) "
                "raw_in_xmx=all but Q8_0/Q8_0_P/Q5_K/Q6_K type_name==ggml_type_name\n",
                dense.size(), dense_native.size(), expert.size(), expert_native.size());
}
#endif

#if defined(W22Y_SYNTAX_LIGHT) && !defined(TEST_GPU_MODE)
// icpx -fsyntax-only probe (--check, Xe-LPG): the embedding lookup and launch_gemm switch for every Wave-22Y type.
[[maybe_unused]] void syntax_probe(sycl::queue& q, const uint8_t* w, const float* x, float* y, const int32_t* ids) {
    for (uint32_t t : kEmbedTypes) launch_embed_lookup(q, t, w, ids, y, 4, 512);
    for (uint32_t t : {GGML_Q2_K, GGML_Q3_K, GGML_IQ4_NL, GGML_IQ4_XS, GGML_MXFP4, GGML_Q5_0})
        launch_gemm(q, t, w, x, y, 256, 512, 4);
}
#endif

// =====================================================================================================================
// GPU
// =====================================================================================================================
#ifdef TEST_GPU_MODE
template<class T>
struct DevBuf {
    sycl::queue* q = nullptr;
    T* p = nullptr;
    size_t n = 0;
    DevBuf(sycl::queue& queue, size_t count) : q(&queue), p(sycl::malloc_device<T>(count, queue)), n(count) {
        if (!p) throw std::runtime_error("device allocation failed");
    }
    DevBuf(sycl::queue& queue, const std::vector<T>& h) : DevBuf(queue, h.size()) {
        q->memcpy(p, h.data(), h.size() * sizeof(T)).wait_and_throw();
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    ~DevBuf() {
        if (p) {
            q->wait();
            sycl::free(p, *q);
        }
    }
};

template<class T>
std::vector<T> read(sycl::queue& q, const T* p, size_t n) {
    q.wait_and_throw();
    std::vector<T> h(n);
    q.memcpy(h.data(), p, n * sizeof(T)).wait_and_throw();
    return h;
}

void gpu_embed(sycl::queue& q) {
    constexpr int V = 16, EMBD = 512;   // MXFP4: 16 rows x 16 blocks = every E8M0 byte once
    const std::vector<int32_t> ids = {3, 0, 15, 7, 7, 1, -1, 12, 9, 4, 14, 2, 11, 5, 10, 6, 8, 13};
    const int M = int(ids.size());
    DevBuf<int32_t> dids(q, ids);
    DevBuf<float> out(q, size_t(M) * EMBD);
    InlineTokens8 inl;
    const int inl_ids[8] = {9, 2, 15, 0, 6, 6, 11, 4};
    for (int i = 0; i < 8; ++i) inl.ids[i] = inl_ids[i];
    for (uint32_t t : kEmbedTypes) {
        auto host = make_rows(t, V, EMBD);
        if (t == GGML_MXFP4)
            for (size_t b = 0; b < host.size() / 17; ++b) host[b * 17] = uint8_t(b);
        const auto table = deq(t, host, V, EMBD);
        DevBuf<uint8_t> w(q, host);
        auto same_row = [&](const float* got, int tok) {
            if (tok < 0) {
                for (int k = 0; k < EMBD; ++k)
                    if (bits(got[k]) != 0u) return false;
                return true;
            }
            return std::memcmp(got, table.data() + size_t(tok) * EMBD, EMBD * sizeof(float)) == 0;
        };
        launch_embed_lookup(q, t, w.p, dids.p, out.p, M, EMBD, 1.0f);
        auto got = read(q, out.p, size_t(M) * EMBD);
        for (int m = 0; m < M; ++m) {
            if (!same_row(got.data() + size_t(m) * EMBD, ids[size_t(m)])) {
                for (int k = 0; k < EMBD; ++k) {
                    const float g = got[size_t(m) * EMBD + size_t(k)];
                    const float r = ids[size_t(m)] < 0 ? 0.0f : table[size_t(ids[size_t(m)]) * EMBD + size_t(k)];
                    if (bits(g) != bits(r)) {
                        std::fprintf(stderr, "EMBED %s row %d k %d: gpu 0x%08x (%g) cpu 0x%08x (%g)\n", ggml_type_name(t),
                                     m, k, bits(g), double(g), bits(r), double(r));
                        break;
                    }
                }
                check(false, std::string("embed ") + ggml_type_name(t) + " device ids");
            }
        }
        launch_embed_lookup(q, t, w.p, nullptr, out.p, 8, EMBD, 1.0f, inl);
        got = read(q, out.p, size_t(8) * EMBD);
        for (int m = 0; m < 8; ++m)
            check(same_row(got.data() + size_t(m) * EMBD, inl_ids[m]),
                  std::string("embed ") + ggml_type_name(t) + " inline ids");
        std::printf("EMBED %-8s M=%d (ids incl. -1) + M=8 inline memcmp=0 vs dequant_row%s\n", ggml_type_name(t), M,
                    t == GGML_MXFP4 ? " (every E8M0 byte)" : "");
    }
    std::puts("EMBED_PASS types=21");
}

constexpr uint32_t kMatTypes[] = {GGML_Q4_K, GGML_Q5_K, GGML_Q6_K, GGML_Q8_0, GGML_Q5_0,
                                  GGML_IQ4_XS, GGML_IQ4_NL, GGML_IQ3_S, GGML_MXFP4, GGML_BF16};

// FP32 SIMT only (no XMX / FP16 path exists for these): the FP32 accumulation bound. Others: FP16-activation XMX.
double gemm_tol(uint32_t t) { return t == GGML_MXFP4 ? 2e-5 : 4e-3; }

void gpu_gemm(sycl::queue& q) {
    constexpr int N = 1024, K = 1024, MAXM = 64;
    const int Ms[] = {1, 4, 8, 64};
    std::vector<float> xh(size_t(MAXM) * K);
    for (float& v : xh) v = unit();
    DevBuf<float> x(q, xh), y(q, size_t(MAXM) * N), y1(q, size_t(N));
    for (uint32_t t : kMatTypes) {
        const auto host = make_rows(t, N, K);
        const auto wf = deq(t, host, N, K);
        DevBuf<uint8_t> w(q, host);
        std::vector<double> ref(size_t(MAXM) * N), mag(size_t(MAXM) * N);
        for (int m = 0; m < MAXM; ++m)
            for (int n = 0; n < N; ++n) {
                double s = 0, a = 0;
                for (int k = 0; k < K; ++k) {
                    const double p = double(wf[size_t(n) * K + size_t(k)]) * double(xh[size_t(m) * K + size_t(k)]);
                    s += p;
                    a += std::fabs(p);
                }
                ref[size_t(m) * N + size_t(n)] = s;
                mag[size_t(m) * N + size_t(n)] = a;
            }
        std::printf("GEMM %-8s N=%d K=%d", ggml_type_name(t), N, K);
        for (int M : Ms) {
            launch_gemm(q, t, w.p, x.p, y.p, N, K, M);
            const auto got = read(q, y.p, size_t(M) * N);
            double worst = 0;
            for (size_t i = 0; i < got.size(); ++i) {
                require(std::isfinite(got[i]), "finite gemm output");
                worst = std::max(worst, std::fabs(double(got[i]) - ref[i]) / (mag[i] + 1e-30));
            }
            check(worst <= gemm_tol(t), std::string("gemm ") + ggml_type_name(t) + " M=" + std::to_string(M) +
                                            " err/sum|wx| " + std::to_string(worst));
            std::printf(" M=%d:%.2e", M, worst);
        }
        // VerifyScope: rows of an M = 6 launch are bit-identical to each row run alone at M = 1.
        {
            VerifyScope vs(true);
            const GemvPlan plan = kernel_plan::gemv_runtime_plan();   // carries the scope into the launcher
            launch_gemm(q, t, w.p, x.p, y.p, N, K, 6, nullptr, false, false, false, std::nullopt, plan);
            const auto six = read(q, y.p, size_t(6) * N);
            for (int m = 0; m < 6; ++m) {
                launch_gemm(q, t, w.p, x.p + size_t(m) * K, y1.p, N, K, 1, nullptr, false, false, false, std::nullopt, plan);
                const auto one = read(q, y1.p, size_t(N));
                check(std::memcmp(one.data(), six.data() + size_t(m) * N, N * sizeof(float)) == 0,
                      std::string("VerifyScope ") + ggml_type_name(t) + " M=6 row " + std::to_string(m) + " vs M=1");
            }
        }
        std::printf(" (err/sum|wx| <= %.0e) VerifyScope M=6 vs M=1 memcmp=0\n", gemm_tol(t));
    }
    std::printf("GEMM_PASS types=%zu M=1,4,8,64 verify_rows=6\n", std::size(kMatTypes));
}

double act_ref(bool geglu, double g, double u) {
    const double a = geglu ? 0.5 * g * (1.0 + std::tanh(0.7978845608028654 * (g + 0.044715 * g * g * g)))
                           : g / (1.0 + std::exp(-g));
    return a * u;
}

void gpu_moe(sycl::queue& q) {
    constexpr int NE = 8, TOPK = 2, E = 512, FF = 256, MAXM = 64;
    const int Ms[] = {1, 6, 64};
    std::vector<float> xh(size_t(MAXM) * E);
    for (float& v : xh) v = 0.1f * unit();
    std::vector<int32_t> idh(size_t(MAXM) * TOPK);
    std::vector<float> wth(size_t(MAXM) * TOPK);
    for (int m = 0; m < MAXM; ++m) {
        const int a = int(rnd() % NE);
        const int b = (a + 1 + int(rnd() % (NE - 1))) % NE;
        idh[size_t(m) * TOPK] = a;
        idh[size_t(m) * TOPK + 1] = b;
        wth[size_t(m) * TOPK] = 0.25f + float(rnd() % 1000) / 2000.0f;
        wth[size_t(m) * TOPK + 1] = 0.25f + float(rnd() % 1000) / 2000.0f;
    }
    DevBuf<float> x(q, xh), wts(q, wth), out(q, size_t(MAXM) * E), scratch(q, size_t(MAXM) * TOPK * FF * 4);
    DevBuf<int32_t> ids(q, idh);
    for (uint32_t t : kMatTypes) {
        const auto gh = make_rows(t, NE * FF, E), uh = make_rows(t, NE * FF, E), dh = make_rows(t, NE * E, FF);
        const auto gf = deq(t, gh, NE * FF, E), uf = deq(t, uh, NE * FF, E), df = deq(t, dh, NE * E, FF);
        DevBuf<uint8_t> g(q, gh), u(q, uh), d(q, dh);
        const bool strict = t == GGML_MXFP4 || t == GGML_Q5_0;   // scalar FP32 kernels only
        std::printf("MOE %-8s E=%d FF=%d NE=%d top_k=%d", ggml_type_name(t), E, FF, NE, TOPK);
        double worst_all = 0, cos_min = 1;
        for (bool geglu : {false, true}) {
            std::vector<double> ref(size_t(MAXM) * E, 0.0);
            for (int m = 0; m < MAXM; ++m)
                for (int k = 0; k < TOPK; ++k) {
                    const int e = idh[size_t(m) * TOPK + size_t(k)];
                    std::vector<double> act(FF);
                    for (int f = 0; f < FF; ++f) {
                        double gs = 0, us = 0;
                        const size_t r = (size_t(e) * FF + size_t(f)) * E;
                        for (int c = 0; c < E; ++c) {
                            gs += double(gf[r + size_t(c)]) * double(xh[size_t(m) * E + size_t(c)]);
                            us += double(uf[r + size_t(c)]) * double(xh[size_t(m) * E + size_t(c)]);
                        }
                        act[size_t(f)] = act_ref(geglu, gs, us);
                    }
                    for (int o = 0; o < E; ++o) {
                        double s = 0;
                        const size_t r = (size_t(e) * E + size_t(o)) * FF;
                        for (int f = 0; f < FF; ++f) s += double(df[r + size_t(f)]) * act[size_t(f)];
                        ref[size_t(m) * E + size_t(o)] += double(wth[size_t(m) * TOPK + size_t(k)]) * s;
                    }
                }
            for (bool exact : {true, false})
                for (int M : Ms) {
                    launch_moe_ffn(q, t, t, geglu, g.p, u.p, d.p, x.p, ids.p, wts.p, scratch.p, out.p, M, TOPK, FF, E,
                                   false, 0, NE, NE, exact);
                    const auto got = read(q, out.p, size_t(M) * E);
                    double num = 0, den = 0, dot = 0, gg = 0, rr = 0;
                    for (size_t i = 0; i < got.size(); ++i) {
                        require(std::isfinite(got[i]), "finite moe output");
                        num = std::max(num, std::fabs(double(got[i]) - ref[i]));
                        den = std::max(den, std::fabs(ref[i]));
                        dot += double(got[i]) * ref[i];
                        gg += double(got[i]) * double(got[i]);
                        rr += ref[i] * ref[i];
                    }
                    const double rel = num / den, cs = dot / std::sqrt(gg * rr);
                    const std::string tag = std::string(ggml_type_name(t)) + (geglu ? " GeGLU" : " SwiGLU") +
                                            (exact ? " exact" : " fast") + " M=" + std::to_string(M);
                    check(rel <= (strict ? 1e-4 : 2e-2) && cs >= 0.9995,
                          "moe " + tag + " rel " + std::to_string(rel) + " cos " + std::to_string(cs));
                    worst_all = std::max(worst_all, rel);
                    cos_min = std::min(cos_min, cs);
                }
        }
        std::printf(" SwiGLU+GeGLU exact+fast M=1,6,64 max|err|/max|ref|=%.2e (bound %.0e) min_cos=%.7f\n", worst_all,
                    strict ? 1e-4 : 2e-2, cos_min);
    }
    std::printf("MOE_PASS types=%zu acts=2 policies=2 M=1,6,64\n", std::size(kMatTypes));
}

void gpu_main() {
    const char* mask = std::getenv("ZE_AFFINITY_MASK");
    const char* sel = std::getenv("ONEAPI_DEVICE_SELECTOR");
    const std::string card = mask ? mask : "";
    check((card == "4" || card == "5") && sel && std::string(sel) == "level_zero:0",
          "requires ZE_AFFINITY_MASK=4 or 5 and ONEAPI_DEVICE_SELECTOR=level_zero:0");
    const auto devices = sycl::device::get_devices(sycl::info::device_type::gpu);
    check(devices.size() == 1, "exactly one masked GPU");
    const auto& device = devices.front();
    const std::string pci = device.get_info<sycl::ext::intel::info::device::pci_address>();
    check(pci == (card == "4" ? "0000:a3:00.0" : "0000:e3:00.0"), "masked card PCI address " + pci);
    std::printf("GPU Card %s PCI %s %s\n", card.c_str(), pci.c_str(),
                device.get_info<sycl::info::device::name>().c_str());
    sycl::queue q(device, sycl::property::queue::in_order{});
    gpu_embed(q);
    gpu_gemm(q);
    gpu_moe(q);
    q.wait_and_throw();
    std::printf("GPU_PASS checks=%d\n", g_checks);
}
#endif
}  // namespace

int main() {
    std::setvbuf(stdout, nullptr, _IOLBF, 0);   // keep stdout and stderr in order in the logs
    try {
        test_e8m0_mxfp4();
        test_mxfp8();
        test_random_formats();
        test_embed_host();
#ifdef W22Y_DSV41_PRED
        test_dsv41_predicates();
#else
        std::puts("SKIPPED DSV41 predicates (built without -DW22Y_DSV41_PRED)");
#endif
        std::printf("HOST checks=%d values=%zu failures=0\n", g_checks, g_values);
#ifdef TEST_GPU_MODE
        gpu_main();
#endif
        std::puts("ALL PASS");
        return 0;
    } catch (const std::exception& e) {
        std::fprintf(stderr, "FAIL: %s\n", e.what());
        return 1;
    }
}
