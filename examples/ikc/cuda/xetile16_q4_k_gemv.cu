// SPDX-License-Identifier: MIT-0
//
// Portable CUDA / HIP reference GEMV consumer for xetile16_v0 (Q4_K).
//
// Layout contract (spec/ikc/layouts/xetile16_v0.md):
//   - Matrix W[N, K] is tiled into 16-row x 256-col tiles (N % 16 == 0, K % 256 == 0).
//   - Each Q4_K tile stores 36 coalesced 32-bit dword fields across 16 rows:
//       field d =  0..31 : qs[4*d .. 4*d + 3]     (128 nibble bytes)
//       field d = 32..34 : scales[4*(d-32) .. +3] (12 scale/min bytes)
//       field d = 35     : low16 = FP16 d, high16 = FP16 dmin
//   - Lane r in [0, 15] reads field d of tile (band, t) at:
//       w_tiled_dw[((band * tiles_per_row + t) * 36 + d) * 16 + r]
//     yielding unit-stride coalesced 64-byte loads per 16-lane half-warp.
//
// Compiles cleanly with zero framework dependencies under both nvcc and hipcc:
//   nvcc -O2 --ptxas-options=-v -c examples/ikc/cuda/xetile16_q4_k_gemv.cu -o xetile16_q4_k_gemv.o
//   hipcc -O2 -c examples/ikc/cuda/xetile16_q4_k_gemv.cu -o xetile16_q4_k_gemv.o

#ifdef __HIP_PLATFORM_AMD__
#include <hip/hip_runtime.h>
#endif
#include <stdint.h>

static __device__ __forceinline__ float ikc_fp16_bits_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)(h & 0x8000u)) << 16;
    uint32_t exp  = (uint32_t)((h >> 10) & 0x1Fu);
    uint32_t frac = (uint32_t)(h & 0x03FFu);
    uint32_t bits;
    if (exp == 0u) {
        if (frac == 0u) {
            bits = sign;
        } else {
            uint32_t e = 113u;
            while ((frac & 0x0400u) == 0u) {
                frac <<= 1;
                --e;
            }
            bits = sign | (e << 23) | ((frac & 0x03FFu) << 13);
        }
    } else if (exp == 31u) {
        bits = sign | 0x7F800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    return __uint_as_float(bits);
}

static __device__ __forceinline__ void ikc_decode_q4_k_scales(
    const uint32_t sc_dw[3],
    uint8_t sc[8],
    uint8_t mn[8]
) {
    uint8_t raw[12];
    #pragma unroll
    for (int j = 0; j < 3; ++j) {
        raw[4 * j + 0] = (uint8_t)(sc_dw[j] & 0xFFu);
        raw[4 * j + 1] = (uint8_t)((sc_dw[j] >> 8) & 0xFFu);
        raw[4 * j + 2] = (uint8_t)((sc_dw[j] >> 16) & 0xFFu);
        raw[4 * j + 3] = (uint8_t)((sc_dw[j] >> 24) & 0xFFu);
    }
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        sc[j] = (uint8_t)(raw[j] & 63u);
        mn[j] = (uint8_t)(raw[j + 4] & 63u);
    }
    #pragma unroll
    for (int j = 4; j < 8; ++j) {
        sc[j] = (uint8_t)((raw[j + 4] & 0x0Fu) | ((raw[j - 4] >> 6) << 4));
        mn[j] = (uint8_t)((raw[j + 4] >> 4) | ((raw[j] >> 6) << 4));
    }
}

// Launch with blockDim.x a multiple of 16 (e.g. 32 or 64) and gridDim.x = (N + blockDim.x - 1) / blockDim.x.
extern "C" __global__ void ikc_xetile16_q4_k_gemv_f32(
    const uint32_t *__restrict__ w_tiled_dw,
    const float *__restrict__ x,
    float *__restrict__ y,
    int32_t N,
    int32_t K
) {
    const uint32_t row = (uint32_t)blockIdx.x * (uint32_t)blockDim.x + (uint32_t)threadIdx.x;
    if ((int32_t)row >= N) {
        return;
    }
    const size_t band = (size_t)(row >> 4);
    const size_t lane = (size_t)(row & 15u);
    const size_t tiles_per_row = (size_t)K / 256u;

    float acc = 0.0f;
    for (size_t t = 0; t < tiles_per_row; ++t) {
        const uint32_t *tile = w_tiled_dw + (band * tiles_per_row + t) * (36u * 16u);
        const float *xt = x + t * 256u;

        const uint32_t d_dmin = tile[35u * 16u + lane];
        const float d    = ikc_fp16_bits_to_f32((uint16_t)(d_dmin & 0xFFFFu));
        const float dmin = ikc_fp16_bits_to_f32((uint16_t)(d_dmin >> 16));

        uint32_t sc_dw[3];
        sc_dw[0] = tile[32u * 16u + lane];
        sc_dw[1] = tile[33u * 16u + lane];
        sc_dw[2] = tile[34u * 16u + lane];

        uint8_t sc[8], mn[8];
        ikc_decode_q4_k_scales(sc_dw, sc, mn);

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            const float d1 = d * (float)sc[2 * g];
            const float m1 = dmin * (float)mn[2 * g];
            const float d2 = d * (float)sc[2 * g + 1];
            const float m2 = dmin * (float)mn[2 * g + 1];
            const float *xg = xt + (size_t)g * 64u;

            #pragma unroll
            for (int w = 0; w < 8; ++w) {
                const uint32_t qword = tile[(size_t)(g * 8 + w) * 16u + lane];
                #pragma unroll
                for (int b = 0; b < 4; ++b) {
                    const uint32_t bv = (qword >> (8 * b)) & 0xFFu;
                    const int idx = w * 4 + b;
                    acc = fmaf(d1 * (float)(bv & 0x0Fu) - m1, xg[idx], acc);
                    acc = fmaf(d2 * (float)(bv >> 4) - m2, xg[idx + 32], acc);
                }
            }
        }
    }
    y[row] = acc;
}
