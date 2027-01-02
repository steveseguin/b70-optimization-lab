/*
 * SPDX-License-Identifier: MIT-0
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of
 * this software and associated documentation files (the "Software"), to deal in
 * the Software without restriction, including without limitation the rights to
 * use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies
 * of the Software, and to permit persons to whom the Software is furnished to do
 * so.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
 * FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
 * AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
 * LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
 * OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
 * SOFTWARE.
 *
 * -----------------------------------------------------------------------------
 * k5_s8x8_guard.c — Pure freestanding ISO C99 reference oracle for BACKLOG K5.
 * Zero heap allocation, zero libm, zero libc undefined symbols.
 */

#include "k5_s8x8_guard.h"

/* =========================================================================
 * Internal Overflow-Safe & Freestanding Helpers
 * ========================================================================= */

static uint64_t k5_f64_to_bits(double v) {
    union {
        double   d;
        uint64_t u;
    } pun;
    pun.d = v;
    return pun.u;
}

static double k5_bits_to_f64(uint64_t b) {
    union {
        uint64_t u;
        double   d;
    } pun;
    pun.u = b;
    return pun.d;
}

static int k5_f64_is_finite(double v) {
    uint64_t bits = k5_f64_to_bits(v);
    uint64_t exp_mask = 0x7FF0000000000000ULL;
    return (bits & exp_mask) != exp_mask;
}

static double k5_f64_abs(double v) {
    uint64_t bits = k5_f64_to_bits(v) & 0x7FFFFFFFFFFFFFFFULL;
    return k5_bits_to_f64(bits);
}

static int k5_mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out) {
    if (a == 0u || b == 0u) {
        *out = 0u;
        return 0;
    }
    if (a > (UINT64_MAX / b)) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static int k5_add_u64_ovf(uint64_t a, uint64_t b, uint64_t *out) {
    if (a > (UINT64_MAX - b)) {
        return 1;
    }
    *out = a + b;
    return 0;
}

static int k5_mul_size_ovf(size_t a, size_t b, size_t *out) {
    if (a == 0u || b == 0u) {
        *out = 0u;
        return 0;
    }
    if (a > (SIZE_MAX / b)) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static int k5_mul_u32_ovf(uint32_t a, uint32_t b, uint32_t *out) {
    if (a == 0u || b == 0u) {
        *out = 0u;
        return 0;
    }
    if (a > (UINT32_MAX / b)) {
        return 1;
    }
    *out = a * b;
    return 0;
}

static int k5_align_up_u64(uint64_t val, uint64_t align, uint64_t *out) {
    uint64_t rem;
    uint64_t add;
    if (align == 0u) {
        return 1;
    }
    rem = val % align;
    if (rem == 0u) {
        *out = val;
        return 0;
    }
    add = align - rem;
    return k5_add_u64_ovf(val, add, out);
}

static uint32_t k5_div_ceil_u32(uint32_t num, uint32_t den) {
    uint32_t q = num / den;
    uint32_t r = num % den;
    return (r != 0u) ? (q + 1u) : q;
}

static int8_t k5_u8_to_i8(uint8_t u) {
    if (u >= 128u) {
        return (int8_t)((int32_t)u - 256);
    }
    return (int8_t)u;
}

static uint8_t k5_i8_to_u8(int8_t v) {
    return (uint8_t)(int32_t)v;
}

static int k5_check_range_u64(uint64_t total, uint64_t off, uint64_t len) {
    uint64_t end;
    if (k5_add_u64_ovf(off, len, &end)) {
        return 0;
    }
    return end <= total;
}

static int k5_check_2d_align_and_stride(uint32_t rows,
                                        uint32_t K,
                                        uint64_t pitch_bytes,
                                        uint64_t base_addr,
                                        uint32_t align_mode,
                                        uint32_t row_tile_align,
                                        uint32_t k_tile_align,
                                        k5_status_t *out_err) {
    if (rows == 0u || K == 0u) {
        *out_err = K5_ERR_BAD_SHAPE;
        return 0;
    }
    if (pitch_bytes < (uint64_t)K) {
        *out_err = K5_ERR_BAD_STRIDE;
        return 0;
    }
    if (align_mode != K5_ALIGN_ANY &&
        align_mode != K5_ALIGN_HW_2D_BLOCK &&
        align_mode != K5_ALIGN_HW_FULL_TILE) {
        *out_err = K5_ERR_INVALID_ARG;
        return 0;
    }
    if (align_mode == K5_ALIGN_HW_2D_BLOCK ||
        align_mode == K5_ALIGN_HW_FULL_TILE) {
        if ((base_addr % (uint64_t)K5_LSC_2D_BASE_ALIGN) != 0u) {
            *out_err = K5_ERR_BAD_ALIGN;
            return 0;
        }
        if (pitch_bytes < (uint64_t)K5_LSC_2D_MIN_PITCH ||
            (pitch_bytes % (uint64_t)K5_LSC_2D_PITCH_ALIGN) != 0u) {
            *out_err = K5_ERR_BAD_ALIGN;
            return 0;
        }
        if ((K % K5_LSC_2D_K_GRAN_I8) != 0u) {
            *out_err = K5_ERR_BAD_SHAPE;
            return 0;
        }
    }
    if (align_mode == K5_ALIGN_HW_FULL_TILE) {
        if ((rows % row_tile_align) != 0u || (K % k_tile_align) != 0u) {
            *out_err = K5_ERR_BAD_SHAPE;
            return 0;
        }
    }
    *out_err = K5_OK;
    return 1;
}

static void k5_init_guard_report(k5_guard_report_t *rep) {
    rep->status = (int32_t)K5_OK;
    rep->ze_hazard_code = 0u;
    rep->threads_per_xc = 0u;
    rep->wave_slots = 0u;
    rep->acc_grfs_per_sg = 0u;
    rep->headroom_grfs_per_sg = 0u;
    rep->k_fold_suggested = 0u;
}

/* =========================================================================
 * Status Strings & SKU Table
 * ========================================================================= */

const char *k5_status_str(k5_status_t st) {
    switch (st) {
        case K5_OK:                         return "K5_OK";
        case K5_ERR_NULL_PTR:               return "K5_ERR_NULL_PTR";
        case K5_ERR_INVALID_ARG:            return "K5_ERR_INVALID_ARG";
        case K5_ERR_BAD_TARGET:             return "K5_ERR_BAD_TARGET";
        case K5_ERR_BAD_SHAPE:              return "K5_ERR_BAD_SHAPE";
        case K5_ERR_BAD_STRIDE:             return "K5_ERR_BAD_STRIDE";
        case K5_ERR_BAD_ALIGN:              return "K5_ERR_BAD_ALIGN";
        case K5_ERR_OVERFLOW:               return "K5_ERR_OVERFLOW";
        case K5_ERR_INT32_OVERFLOW:         return "K5_ERR_INT32_OVERFLOW";
        case K5_ERR_NONFINITE:              return "K5_ERR_NONFINITE";
        case K5_ERR_BUFFER_TOO_SMALL:       return "K5_ERR_BUFFER_TOO_SMALL";
        case K5_ERR_BAD_GRF_SIZE:           return "K5_ERR_BAD_GRF_SIZE";
        case K5_ERR_BAD_SIMD_SIZE:          return "K5_ERR_BAD_SIMD_SIZE";
        case K5_ERR_BAD_WG_SIZE:            return "K5_ERR_BAD_WG_SIZE";
        case K5_ERR_XE2_GRF256_WG512_CRASH: return "K5_ERR_XE2_GRF256_WG512_CRASH";
        case K5_ERR_XE2_GRF128_WG1024:      return "K5_ERR_XE2_GRF128_WG1024";
        case K5_ERR_BAD_NUM_SG:             return "K5_ERR_BAD_NUM_SG";
        case K5_ERR_LOCAL256_REJECTED:      return "K5_ERR_LOCAL256_REJECTED";
        case K5_ERR_BAD_SG_LAYOUT:          return "K5_ERR_BAD_SG_LAYOUT";
        case K5_ERR_SLM_FORBIDDEN:          return "K5_ERR_SLM_FORBIDDEN";
        case K5_ERR_SPILL_NONZERO:          return "K5_ERR_SPILL_NONZERO";
        case K5_ERR_EXTRA_VRAM_FORBIDDEN:   return "K5_ERR_EXTRA_VRAM_FORBIDDEN";
        case K5_ERR_BAD_DPAS_A_OPERAND:     return "K5_ERR_BAD_DPAS_A_OPERAND";
        case K5_ERR_W4A4_FORBIDDEN:         return "K5_ERR_W4A4_FORBIDDEN";
        case K5_ERR_FP64_SPV_FORBIDDEN:     return "K5_ERR_FP64_SPV_FORBIDDEN";
        case K5_ERR_L2_STRIP_TOO_LARGE:     return "K5_ERR_L2_STRIP_TOO_LARGE";
        case K5_ERR_OOB_TILE:               return "K5_ERR_OOB_TILE";
        case K5_ERR_VEC_BAD_MAGIC:          return "K5_ERR_VEC_BAD_MAGIC";
        case K5_ERR_VEC_BAD_CRC:            return "K5_ERR_VEC_BAD_CRC";
        case K5_ERR_VEC_BAD_FORMAT:         return "K5_ERR_VEC_BAD_FORMAT";
        case K5_ERR_VEC_MISMATCH:           return "K5_ERR_VEC_MISMATCH";
        default:                            return "K5_ERR_UNKNOWN";
    }
}

k5_status_t k5_target_get_info(uint32_t target_sku, k5_target_info_t *out_info) {
    const uint64_t gib = 1024ULL * 1024ULL * 1024ULL;
    k5_target_info_t info;

    if (out_info == NULL) {
        return K5_ERR_NULL_PTR;
    }

    switch (target_sku) {
        case K5_TARGET_BMG_G31_B70:
            info.sku = K5_TARGET_BMG_G31_B70;
            info.die_is_g31 = 1u;
            info.xe_core_count = 32u;
            info.xmx_count = 256u;
            info.l2_bytes = K5_BMG_G31_L2_BYTES;
            info.l2_strip_cap_bytes = K5_BMG_G31_L2_STRIP_CAP_BYTES;
            info.vram_bytes = 32ULL * gib;
            info.pin_bw_gbps = 608u;
            info.is_silicon_verified = 1u;
            break;
        case K5_TARGET_BMG_G31_B65:
            info.sku = K5_TARGET_BMG_G31_B65;
            info.die_is_g31 = 1u;
            info.xe_core_count = 20u;
            info.xmx_count = 160u;
            info.l2_bytes = K5_BMG_G31_L2_BYTES; /* <=24 MiB upper bound */
            info.l2_strip_cap_bytes = K5_BMG_G31_L2_STRIP_CAP_BYTES;
            info.vram_bytes = 32ULL * gib;
            info.pin_bw_gbps = 608u;
            info.is_silicon_verified = 0u;
            break;
        case K5_TARGET_BMG_G21_B60:
            info.sku = K5_TARGET_BMG_G21_B60;
            info.die_is_g31 = 0u;
            info.xe_core_count = 20u;
            info.xmx_count = 160u;
            info.l2_bytes = K5_BMG_G21_L2_BYTES;
            info.l2_strip_cap_bytes = K5_BMG_G21_L2_STRIP_CAP_BYTES;
            info.vram_bytes = 24ULL * gib;
            info.pin_bw_gbps = 456u;
            info.is_silicon_verified = 0u;
            break;
        case K5_TARGET_BMG_G21_B580:
            info.sku = K5_TARGET_BMG_G21_B580;
            info.die_is_g31 = 0u;
            info.xe_core_count = 20u;
            info.xmx_count = 160u;
            info.l2_bytes = K5_BMG_G21_L2_BYTES;
            info.l2_strip_cap_bytes = K5_BMG_G21_L2_STRIP_CAP_BYTES;
            info.vram_bytes = 12ULL * gib;
            info.pin_bw_gbps = 456u;
            info.is_silicon_verified = 0u;
            break;
        case K5_TARGET_BMG_G21_B50:
            info.sku = K5_TARGET_BMG_G21_B50;
            info.die_is_g31 = 0u;
            info.xe_core_count = 16u;
            info.xmx_count = 128u;
            info.l2_bytes = K5_BMG_G21_L2_BYTES; /* <=18 MiB upper bound */
            info.l2_strip_cap_bytes = K5_BMG_G21_L2_STRIP_CAP_BYTES;
            info.vram_bytes = 16ULL * gib;
            info.pin_bw_gbps = 224u;
            info.is_silicon_verified = 0u;
            break;
        default:
            return K5_ERR_BAD_TARGET;
    }

    out_info->sku = info.sku;
    out_info->die_is_g31 = info.die_is_g31;
    out_info->xe_core_count = info.xe_core_count;
    out_info->xmx_count = info.xmx_count;
    out_info->l2_bytes = info.l2_bytes;
    out_info->l2_strip_cap_bytes = info.l2_strip_cap_bytes;
    out_info->vram_bytes = info.vram_bytes;
    out_info->pin_bw_gbps = info.pin_bw_gbps;
    out_info->is_silicon_verified = info.is_silicon_verified;
    return K5_OK;
}

/* =========================================================================
 * Little-Endian Serialization & CRC-32C
 * ========================================================================= */

uint32_t k5_rd_u32_le(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

int32_t k5_rd_i32_le(const uint8_t *p) {
    uint32_t u = k5_rd_u32_le(p);
    if (u >= 0x80000000u) {
        return (int32_t)((int64_t)u - 4294967296LL);
    }
    return (int32_t)u;
}

uint64_t k5_rd_u64_le(const uint8_t *p) {
    uint64_t lo = (uint64_t)k5_rd_u32_le(p);
    uint64_t hi = (uint64_t)k5_rd_u32_le(p + 4u);
    return lo | (hi << 32);
}

double k5_rd_f64_le(const uint8_t *p) {
    return k5_bits_to_f64(k5_rd_u64_le(p));
}

void k5_wr_u32_le(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFu);
    p[1] = (uint8_t)((v >> 8) & 0xFFu);
    p[2] = (uint8_t)((v >> 16) & 0xFFu);
    p[3] = (uint8_t)((v >> 24) & 0xFFu);
}

void k5_wr_i32_le(uint8_t *p, int32_t v) {
    k5_wr_u32_le(p, (uint32_t)v);
}

void k5_wr_u64_le(uint8_t *p, uint64_t v) {
    k5_wr_u32_le(p, (uint32_t)(v & 0xFFFFFFFFULL));
    k5_wr_u32_le(p + 4u, (uint32_t)((v >> 32) & 0xFFFFFFFFULL));
}

void k5_wr_f64_le(uint8_t *p, double v) {
    k5_wr_u64_le(p, k5_f64_to_bits(v));
}

uint32_t k5_crc32c(uint32_t seed, const uint8_t *data, size_t len) {
    uint32_t crc = seed ^ 0xFFFFFFFFu;
    size_t i;
    uint32_t b;

    if (data == NULL && len != 0u) {
        return seed;
    }
    for (i = 0u; i < len; ++i) {
        crc ^= (uint32_t)data[i];
        for (b = 0u; b < 8u; ++b) {
            uint32_t mask = (uint32_t)(0u - (crc & 1u));
            crc = (crc >> 1) ^ (0x82F63B78u & mask);
        }
    }
    return crc ^ 0xFFFFFFFFu;
}

int32_t k5_i64_to_i32_sat(int64_t acc, uint32_t *out_did_sat) {
    if (acc > (int64_t)INT32_MAX) {
        if (out_did_sat != NULL) {
            *out_did_sat = 1u;
        }
        return INT32_MAX;
    }
    if (acc < (int64_t)INT32_MIN) {
        if (out_did_sat != NULL) {
            *out_did_sat = 1u;
        }
        return INT32_MIN;
    }
    if (out_did_sat != NULL) {
        *out_did_sat = 0u;
    }
    return (int32_t)acc;
}

/* =========================================================================
 * Runtime Guards, Wave-Slot Folding & L2 Strip Planner
 * ========================================================================= */

k5_status_t k5_validate_grf_wg(uint32_t grf_size,
                               uint32_t simd_size,
                               uint32_t wg_size,
                               uint32_t *out_ze_hazard) {
    if (out_ze_hazard != NULL) {
        *out_ze_hazard = 0u;
    }
    if (grf_size != K5_XE2_GRF128 && grf_size != K5_XE2_GRF256) {
        return K5_ERR_BAD_GRF_SIZE;
    }
    if (simd_size != K5_XE2_SIMD_WIDTH) {
        return K5_ERR_BAD_SIMD_SIZE;
    }
    if (wg_size == 0u || (wg_size % simd_size) != 0u) {
        return K5_ERR_BAD_WG_SIZE;
    }
    if (grf_size == K5_XE2_GRF256 && wg_size > K5_XE2_GRF256_MAX_WG) {
        if (out_ze_hazard != NULL) {
            *out_ze_hazard = K5_ZE_ERR_LOAD_0X78000013;
        }
        return K5_ERR_XE2_GRF256_WG512_CRASH;
    }
    if (grf_size == K5_XE2_GRF128 && wg_size > K5_XE2_GRF128_MAX_WG) {
        return K5_ERR_XE2_GRF128_WG1024;
    }
    return K5_OK;
}

k5_status_t k5_compute_wave_slots(uint32_t target_sku,
                                  uint32_t grf_size,
                                  uint32_t simd_size,
                                  uint32_t wg_size,
                                  uint32_t launch_wgs,
                                  uint32_t *out_wave_slots,
                                  uint32_t *out_k_fold) {
    k5_target_info_t info;
    k5_status_t st;
    uint32_t threads_per_xc;
    uint32_t sgs_per_wg;
    uint32_t total_hw_threads;
    uint32_t wave_slots;
    uint32_t k_fold = 1u;

    if (out_wave_slots == NULL || out_k_fold == NULL) {
        return K5_ERR_NULL_PTR;
    }
    st = k5_target_get_info(target_sku, &info);
    if (st != K5_OK) {
        return st;
    }
    st = k5_validate_grf_wg(grf_size, simd_size, wg_size, NULL);
    if (st != K5_OK) {
        return st;
    }

    threads_per_xc = (grf_size == K5_XE2_GRF256)
                         ? K5_XE2_GRF256_THREADS_PER_XC
                         : K5_XE2_GRF128_THREADS_PER_XC;
    sgs_per_wg = wg_size / simd_size;
    if (k5_mul_u32_ovf(info.xe_core_count, threads_per_xc, &total_hw_threads)) {
        return K5_ERR_OVERFLOW;
    }
    if (sgs_per_wg == 0u || sgs_per_wg > threads_per_xc) {
        return K5_ERR_BAD_NUM_SG;
    }
    wave_slots = total_hw_threads / sgs_per_wg;
    if (wave_slots == 0u) {
        return K5_ERR_BAD_WG_SIZE;
    }

    if (launch_wgs > wave_slots) {
        uint32_t three_ws;
        if (k5_mul_u32_ovf(wave_slots, 3u, &three_ws)) {
            return K5_ERR_OVERFLOW;
        }
        if (launch_wgs <= (three_ws / 2u)) {
            k_fold = 2u;
        }
    }

    *out_wave_slots = wave_slots;
    *out_k_fold = k_fold;
    return K5_OK;
}

k5_status_t k5_validate_kernel_desc(const k5_kernel_desc_t *desc,
                                    uint32_t launch_wgs,
                                    k5_guard_report_t *out_report) {
    k5_guard_report_t rep;
    k5_target_info_t info;
    k5_status_t st;
    uint32_t sg_prod = 0u;
    uint32_t wg_calc = 0u;
    uint32_t wave_slots = 0u;
    uint32_t k_fold = 1u;

    if (desc == NULL || out_report == NULL) {
        return K5_ERR_NULL_PTR;
    }
    k5_init_guard_report(&rep);

    st = k5_target_get_info(desc->target, &info);
    if (st != K5_OK) {
        rep.status = (int32_t)st;
        *out_report = rep;
        return st;
    }

    /* Check Trap #5 (0x78000013) GRF/SIMD/WG hard guard first. */
    st = k5_validate_grf_wg(desc->grf_size, desc->simd_size, desc->wg_size,
                            &rep.ze_hazard_code);
    if (st != K5_OK) {
        rep.status = (int32_t)st;
        *out_report = rep;
        return st;
    }

    rep.threads_per_xc = (desc->grf_size == K5_XE2_GRF256)
                             ? K5_XE2_GRF256_THREADS_PER_XC
                             : K5_XE2_GRF128_THREADS_PER_XC;

    /* Check subgroup count consistency before layout preference checks. */
    if (k5_mul_u32_ovf(desc->sg_m_count, desc->sg_n_count, &sg_prod) ||
        desc->num_sg == 0u ||
        sg_prod != desc->num_sg) {
        rep.status = (int32_t)K5_ERR_BAD_NUM_SG;
        *out_report = rep;
        return K5_ERR_BAD_NUM_SG;
    }
    if (k5_mul_u32_ovf(desc->num_sg, desc->simd_size, &wg_calc) ||
        wg_calc != desc->wg_size) {
        rep.status = (int32_t)K5_ERR_BAD_NUM_SG;
        *out_report = rep;
        return K5_ERR_BAD_NUM_SG;
    }

    /* Explicit Trap #16 rejection: Local=256 (4x4 SGs) regresses L2-strip DPAS. */
    if (desc->wg_size == K5_L256_WG_SIZE &&
        desc->sg_m_count == K5_L256_SG_M &&
        desc->sg_n_count == K5_L256_SG_N) {
        rep.status = (int32_t)K5_ERR_LOCAL256_REJECTED;
        *out_report = rep;
        return K5_ERR_LOCAL256_REJECTED;
    }

    /* K5 L2-strip prefill requires 256-GRF, Local=512 (8x4 = 32 SGs). */
    if (desc->grf_size != K5_XE2_GRF256) {
        rep.status = (int32_t)K5_ERR_BAD_GRF_SIZE;
        *out_report = rep;
        return K5_ERR_BAD_GRF_SIZE;
    }
    if (desc->sg_m_count != K5_L512_SG_M ||
        desc->sg_n_count != K5_L512_SG_N ||
        desc->num_sg != K5_L512_NUM_SG ||
        desc->wg_size != K5_L512_WG_SIZE) {
        rep.status = (int32_t)K5_ERR_BAD_SG_LAYOUT;
        *out_report = rep;
        return K5_ERR_BAD_SG_LAYOUT;
    }

    /* Zero SLM, zero spills/private/scratch, zero extra permanent weight VRAM. */
    if (desc->slm_bytes != 0u) {
        rep.status = (int32_t)K5_ERR_SLM_FORBIDDEN;
        *out_report = rep;
        return K5_ERR_SLM_FORBIDDEN;
    }
    if (desc->spill_bytes != 0u ||
        desc->private_bytes != 0u ||
        desc->scratch_bytes != 0u) {
        rep.status = (int32_t)K5_ERR_SPILL_NONZERO;
        *out_report = rep;
        return K5_ERR_SPILL_NONZERO;
    }
    if (desc->extra_weight_vram_bytes != 0u) {
        rep.status = (int32_t)K5_ERR_EXTRA_VRAM_FORBIDDEN;
        *out_report = rep;
        return K5_ERR_EXTRA_VRAM_FORBIDDEN;
    }

    /* SIMD16 DPAS operand-A short8 rule, Trap #13 W4A4 ban, zero FP64 .spv. */
    if (desc->uses_short_a_operand != 1u) {
        rep.status = (int32_t)K5_ERR_BAD_DPAS_A_OPERAND;
        *out_report = rep;
        return K5_ERR_BAD_DPAS_A_OPERAND;
    }
    if (desc->uses_w4a4 != 0u) {
        rep.status = (int32_t)K5_ERR_W4A4_FORBIDDEN;
        *out_report = rep;
        return K5_ERR_W4A4_FORBIDDEN;
    }
    if (desc->uses_fp64_spv != 0u) {
        rep.status = (int32_t)K5_ERR_FP64_SPV_FORBIDDEN;
        *out_report = rep;
        return K5_ERR_FP64_SPV_FORBIDDEN;
    }

    st = k5_compute_wave_slots(desc->target, desc->grf_size, desc->simd_size,
                               desc->wg_size, launch_wgs, &wave_slots, &k_fold);
    if (st != K5_OK) {
        rep.status = (int32_t)st;
        *out_report = rep;
        return st;
    }

    rep.status = (int32_t)K5_OK;
    rep.wave_slots = wave_slots;
    rep.acc_grfs_per_sg = K5_L512_ACC_GRFS_256;
    rep.headroom_grfs_per_sg = K5_XE2_GRF256 - K5_L512_ACC_GRFS_256;
    rep.k_fold_suggested = k_fold;
    *out_report = rep;
    return K5_OK;
}

k5_status_t k5_plan_l2_strip(uint32_t target_sku,
                             uint32_t n_strip,
                             uint32_t K,
                             k5_l2_strip_plan_t *out_plan) {
    k5_target_info_t info;
    k5_status_t st;
    uint64_t raw_w = 0u;
    uint64_t raw_s = 0u;
    uint64_t w_aligned = 0u;
    uint64_t s_aligned = 0u;
    uint64_t total = 0u;

    if (out_plan == NULL) {
        return K5_ERR_NULL_PTR;
    }
    st = k5_target_get_info(target_sku, &info);
    if (st != K5_OK) {
        return st;
    }
    if (n_strip == 0u || K == 0u) {
        return K5_ERR_BAD_SHAPE;
    }
    if (k5_mul_u64_ovf((uint64_t)n_strip, (uint64_t)K, &raw_w) ||
        k5_mul_u64_ovf((uint64_t)n_strip, 4ULL, &raw_s) ||
        k5_align_up_u64(raw_w, 64ULL, &w_aligned) ||
        k5_align_up_u64(raw_s, 64ULL, &s_aligned) ||
        k5_add_u64_ovf(w_aligned, s_aligned, &total)) {
        return K5_ERR_OVERFLOW;
    }
    if (total > (uint64_t)info.l2_strip_cap_bytes) {
        return K5_ERR_L2_STRIP_TOO_LARGE;
    }

    out_plan->n_strip = n_strip;
    out_plan->K = K;
    out_plan->weights_i8_bytes = w_aligned;
    out_plan->scales_f32_bytes = s_aligned;
    out_plan->total_strip_bytes = total;
    out_plan->permanent_extra_vram_bytes = 0u;
    out_plan->fits_l2_cap = 1u;
    return K5_OK;
}

k5_status_t k5_tile_map(const k5_tile_map_req_t *req, k5_tile_map_out_t *out_map) {
    k5_target_info_t info;
    k5_status_t st;
    uint32_t ze_hazard = 0u;
    uint32_t group_m;
    uint32_t num_m_tiles;
    uint32_t num_n_tiles;
    uint32_t total_wgs = 0u;
    uint32_t group_wgs = 0u;
    uint32_t group_id;
    uint32_t first_m;
    uint32_t rem_m;
    uint32_t cur_gm;
    uint32_t in_group;
    uint32_t tile_m;
    uint32_t tile_n;
    uint32_t sg_m;
    uint32_t sg_n;
    uint32_t m0;
    uint32_t n0;
    uint32_t valid_m;
    uint32_t valid_n;
    uint32_t wave_slots = 0u;
    uint32_t k_fold = 1u;
    uint64_t min_ldc_bytes;
    uint64_t sg_prod_check;

    if (req == NULL || out_map == NULL) {
        return K5_ERR_NULL_PTR;
    }
    st = k5_target_get_info(req->target, &info);
    if (st != K5_OK) {
        return st;
    }
    st = k5_validate_grf_wg(req->grf_size, req->simd_size, req->wg_size, &ze_hazard);
    if (st != K5_OK) {
        return st;
    }

    sg_prod_check = (uint64_t)req->sg_m_count * (uint64_t)req->sg_n_count;
    if (sg_prod_check == 0u ||
        sg_prod_check != (uint64_t)(req->wg_size / req->simd_size)) {
        return K5_ERR_BAD_NUM_SG;
    }
    if (req->wg_size == K5_L256_WG_SIZE &&
        req->sg_m_count == K5_L256_SG_M &&
        req->sg_n_count == K5_L256_SG_N) {
        return K5_ERR_LOCAL256_REJECTED;
    }
    if (req->grf_size != K5_XE2_GRF256) {
        return K5_ERR_BAD_GRF_SIZE;
    }
    if (req->wg_size != K5_L512_WG_SIZE ||
        req->sg_m_count != K5_L512_SG_M ||
        req->sg_n_count != K5_L512_SG_N) {
        return K5_ERR_BAD_SG_LAYOUT;
    }

    /* Validate matrix dimensions, strides, and bmg_g31/g21 2D block alignments. */
    if (!k5_check_2d_align_and_stride(req->M, req->K, req->lda_bytes,
                                      req->base_a_addr, req->align_mode,
                                      K5_L512_WG_TILE_M, K5_DPAS_K_I8, &st)) {
        return st;
    }
    if (!k5_check_2d_align_and_stride(req->N, req->K, req->ldb_bytes,
                                      req->base_b_addr, req->align_mode,
                                      K5_L512_WG_TILE_N, K5_DPAS_K_I8, &st)) {
        return st;
    }
    if (req->ldc_elems < (uint64_t)req->N) {
        return K5_ERR_BAD_STRIDE;
    }
    if (req->align_mode == K5_ALIGN_HW_2D_BLOCK ||
        req->align_mode == K5_ALIGN_HW_FULL_TILE) {
        if ((req->base_c_addr % (uint64_t)K5_SCALE_ALIGN) != 0u) {
            return K5_ERR_BAD_ALIGN;
        }
        if (k5_mul_u64_ovf(req->ldc_elems, 4ULL, &min_ldc_bytes)) {
            return K5_ERR_OVERFLOW;
        }
        if ((min_ldc_bytes % (uint64_t)K5_SCALE_ALIGN) != 0u) {
            return K5_ERR_BAD_ALIGN;
        }
    }

    group_m = (req->group_size_m == 0u) ? K5_DEFAULT_GROUP_SIZE_M : req->group_size_m;
    if (group_m > K5_MAX_GROUP_SIZE_M) {
        return K5_ERR_INVALID_ARG;
    }

    num_m_tiles = k5_div_ceil_u32(req->M, K5_L512_WG_TILE_M);
    num_n_tiles = k5_div_ceil_u32(req->N, K5_L512_WG_TILE_N);
    if (k5_mul_u32_ovf(num_m_tiles, num_n_tiles, &total_wgs)) {
        return K5_ERR_OVERFLOW;
    }
    if (req->pid >= total_wgs || req->sg_id >= K5_L512_NUM_SG) {
        return K5_ERR_OOB_TILE;
    }

    /* GROUP_SIZE_M L2 swizzle: adjacent WGs share N-strips in L2 cache. */
    if (k5_mul_u32_ovf(group_m, num_n_tiles, &group_wgs)) {
        return K5_ERR_OVERFLOW;
    }
    group_id = req->pid / group_wgs;
    first_m = group_id * group_m;
    rem_m = num_m_tiles - first_m;
    cur_gm = (rem_m < group_m) ? rem_m : group_m;
    in_group = req->pid % group_wgs;
    tile_m = first_m + (in_group % cur_gm);
    tile_n = in_group / cur_gm;

    sg_m = req->sg_id >> 2;
    sg_n = req->sg_id & 3u;
    if (k5_mul_u32_ovf(tile_m, K5_L512_WG_TILE_M, &m0) ||
        m0 > (UINT32_MAX - (sg_m * K5_L512_SG_TILE_M))) {
        return K5_ERR_OVERFLOW;
    }
    m0 += sg_m * K5_L512_SG_TILE_M;

    if (k5_mul_u32_ovf(tile_n, K5_L512_WG_TILE_N, &n0) ||
        n0 > (UINT32_MAX - (sg_n * K5_L512_SG_TILE_N))) {
        return K5_ERR_OVERFLOW;
    }
    n0 += sg_n * K5_L512_SG_TILE_N;

    if (m0 >= req->M) {
        valid_m = 0u;
    } else if ((req->M - m0) < K5_L512_SG_TILE_M) {
        valid_m = req->M - m0;
    } else {
        valid_m = K5_L512_SG_TILE_M;
    }

    if (n0 >= req->N) {
        valid_n = 0u;
    } else if ((req->N - n0) < K5_L512_SG_TILE_N) {
        valid_n = req->N - n0;
    } else {
        valid_n = K5_L512_SG_TILE_N;
    }

    st = k5_compute_wave_slots(req->target, req->grf_size, req->simd_size,
                               req->wg_size, total_wgs, &wave_slots, &k_fold);
    if (st != K5_OK) {
        return st;
    }

    out_map->num_m_tiles = num_m_tiles;
    out_map->num_n_tiles = num_n_tiles;
    out_map->total_wgs = total_wgs;
    out_map->tile_m = tile_m;
    out_map->tile_n = tile_n;
    out_map->sg_m = sg_m;
    out_map->sg_n = sg_n;
    out_map->m0 = m0;
    out_map->n0 = n0;
    out_map->valid_m = valid_m;
    out_map->valid_n = valid_n;
    out_map->is_tail_m = (valid_m < K5_L512_SG_TILE_M) ? 1u : 0u;
    out_map->is_tail_n = (valid_n < K5_L512_SG_TILE_N) ? 1u : 0u;
    out_map->wave_slots = wave_slots;
    out_map->k_fold_suggested = k_fold;
    out_map->acc_grfs_per_sg = K5_L512_ACC_GRFS_256;
    out_map->headroom_grfs_per_sg = K5_XE2_GRF256 - K5_L512_ACC_GRFS_256;
    return K5_OK;
}

/* =========================================================================
 * 16r8x1c VNNI B-Operand & 8r16x1c A-Operand Tile Packers/Unpackers
 * ========================================================================= */

k5_status_t k5_b_pack_16r8x1c_tile(const int8_t *B_i8,
                                   uint32_t N,
                                   uint32_t K,
                                   size_t ldb_bytes,
                                   uint32_t n0,
                                   uint32_t k0,
                                   uint32_t align_mode,
                                   uint64_t base_b_addr,
                                   k5_vnni_b_16r8x1c_t *out_tile) {
    k5_status_t st = K5_OK;
    size_t total_check = 0u;
    uint32_t k_group;
    uint32_t n_local;
    k5_vnni_b_16r8x1c_t tmp;

    if (B_i8 == NULL || out_tile == NULL) {
        return K5_ERR_NULL_PTR;
    }
    if (!k5_check_2d_align_and_stride(N, K, (uint64_t)ldb_bytes, base_b_addr,
                                      align_mode, K5_BLOCK_16R8X1C_ROWS,
                                      K5_BLOCK_16R8X1C_K_BYTES, &st)) {
        return st;
    }
    if (n0 >= N || k0 >= K) {
        return K5_ERR_OOB_TILE;
    }
    if (align_mode != K5_ALIGN_ANY && (k0 % K5_LSC_2D_K_GRAN_I8) != 0u) {
        return K5_ERR_BAD_ALIGN;
    }
    if (k5_mul_size_ovf((size_t)N, ldb_bytes, &total_check)) {
        return K5_ERR_OVERFLOW;
    }

    for (k_group = 0u; k_group < K5_BLOCK_16R8X1C_COLS_U32; ++k_group) {
        uint32_t base_k_off = k_group * 4u;
        for (n_local = 0u; n_local < K5_BLOCK_16R8X1C_ROWS; ++n_local) {
            uint32_t word = 0u;
            if (n_local < (N - n0)) {
                uint32_t n_idx = n0 + n_local;
                const int8_t *row_ptr = B_i8 + ((size_t)n_idx * ldb_bytes);
                uint32_t b;
                for (b = 0u; b < 4u; ++b) {
                    uint32_t k_off = base_k_off + b;
                    if (k_off < (K - k0)) {
                        uint8_t byte_val = k5_i8_to_u8(row_ptr[k0 + k_off]);
                        word |= ((uint32_t)byte_val) << (b * 8u);
                    }
                }
            }
            tmp.words[k_group * K5_BLOCK_16R8X1C_ROWS + n_local] = word;
        }
    }

    {
        uint32_t idx;
        for (idx = 0u; idx < K5_BLOCK_16R8X1C_WORDS; ++idx) {
            out_tile->words[idx] = tmp.words[idx];
        }
    }
    return K5_OK;
}

k5_status_t k5_b_unpack_16r8x1c_tile(const k5_vnni_b_16r8x1c_t *tile,
                                     int8_t *B_out,
                                     uint32_t N,
                                     uint32_t K,
                                     size_t ldb_bytes,
                                     uint32_t n0,
                                     uint32_t k0) {
    size_t total_check = 0u;
    uint32_t n_local;
    uint32_t k_group;

    if (tile == NULL || B_out == NULL) {
        return K5_ERR_NULL_PTR;
    }
    if (N == 0u || K == 0u) {
        return K5_ERR_BAD_SHAPE;
    }
    if (ldb_bytes < (size_t)K) {
        return K5_ERR_BAD_STRIDE;
    }
    if (n0 >= N || k0 >= K) {
        return K5_ERR_OOB_TILE;
    }
    if (k5_mul_size_ovf((size_t)N, ldb_bytes, &total_check)) {
        return K5_ERR_OVERFLOW;
    }

    for (n_local = 0u; n_local < K5_BLOCK_16R8X1C_ROWS; ++n_local) {
        if (n_local >= (N - n0)) {
            break;
        }
        {
            uint32_t n_idx = n0 + n_local;
            int8_t *row_ptr = B_out + ((size_t)n_idx * ldb_bytes);
            for (k_group = 0u; k_group < K5_BLOCK_16R8X1C_COLS_U32; ++k_group) {
                uint32_t word = tile->words[k_group * K5_BLOCK_16R8X1C_ROWS + n_local];
                uint32_t base_k_off = k_group * 4u;
                uint32_t b;
                for (b = 0u; b < 4u; ++b) {
                    uint32_t k_off = base_k_off + b;
                    if (k_off < (K - k0)) {
                        uint8_t byte_val = (uint8_t)((word >> (b * 8u)) & 0xFFu);
                        row_ptr[k0 + k_off] = k5_u8_to_i8(byte_val);
                    }
                }
            }
        }
    }
    return K5_OK;
}

k5_status_t k5_b_extract_i8_16r8x1c(const k5_vnni_b_16r8x1c_t *tile,
                                    uint32_t n_local,
                                    uint32_t k_local,
                                    int8_t *out_val) {
    uint32_t k_group;
    uint32_t byte_idx;
    uint32_t word;
    uint8_t byte_val;

    if (tile == NULL || out_val == NULL) {
        return K5_ERR_NULL_PTR;
    }
    if (n_local >= K5_BLOCK_16R8X1C_ROWS || k_local >= K5_BLOCK_16R8X1C_K_BYTES) {
        return K5_ERR_OOB_TILE;
    }
    k_group = k_local >> 2;
    byte_idx = k_local & 3u;
    word = tile->words[k_group * K5_BLOCK_16R8X1C_ROWS + n_local];
    byte_val = (uint8_t)((word >> (byte_idx * 8u)) & 0xFFu);
    *out_val = k5_u8_to_i8(byte_val);
    return K5_OK;
}

k5_status_t k5_b_pack_16r8x1c_matrix(const int8_t *B_i8,
                                     uint32_t N,
                                     uint32_t K,
                                     size_t ldb_bytes,
                                     k5_vnni_b_16r8x1c_t *out_tiles,
                                     size_t max_tiles,
                                     size_t *out_num_tiles) {
    uint32_t n_tiles;
    uint32_t k_tiles;
    size_t need_tiles = 0u;
    uint32_t tn;
    uint32_t tk;
    size_t idx = 0u;

    if (B_i8 == NULL || out_tiles == NULL || out_num_tiles == NULL) {
        return K5_ERR_NULL_PTR;
    }
    if (N == 0u || K == 0u) {
        return K5_ERR_BAD_SHAPE;
    }
    if (ldb_bytes < (size_t)K) {
        return K5_ERR_BAD_STRIDE;
    }
    n_tiles = k5_div_ceil_u32(N, K5_BLOCK_16R8X1C_ROWS);
    k_tiles = k5_div_ceil_u32(K, K5_BLOCK_16R8X1C_K_BYTES);
    if (k5_mul_size_ovf((size_t)n_tiles, (size_t)k_tiles, &need_tiles)) {
        return K5_ERR_OVERFLOW;
    }
    if (max_tiles < need_tiles) {
        return K5_ERR_BUFFER_TOO_SMALL;
    }

    for (tn = 0u; tn < n_tiles; ++tn) {
        for (tk = 0u; tk < k_tiles; ++tk) {
            k5_status_t st = k5_b_pack_16r8x1c_tile(
                B_i8, N, K, ldb_bytes,
                tn * K5_BLOCK_16R8X1C_ROWS,
                tk * K5_BLOCK_16R8X1C_K_BYTES,
                K5_ALIGN_ANY, 0u, &out_tiles[idx]);
            if (st != K5_OK) {
                return st;
            }
            idx++;
        }
    }
    *out_num_tiles = need_tiles;
    return K5_OK;
}

k5_status_t k5_b_unpack_16r8x1c_matrix(const k5_vnni_b_16r8x1c_t *tiles,
                                       size_t num_tiles,
                                       int8_t *B_out,
                                       uint32_t N,
                                       uint32_t K,
                                       size_t ldb_bytes) {
    uint32_t n_tiles;
    uint32_t k_tiles;
    size_t need_tiles = 0u;
    uint32_t tn;
    uint32_t tk;
    size_t idx = 0u;

    if (tiles == NULL || B_out == NULL) {
        return K5_ERR_NULL_PTR;
    }
    if (N == 0u || K == 0u) {
        return K5_ERR_BAD_SHAPE;
    }
    if (ldb_bytes < (size_t)K) {
        return K5_ERR_BAD_STRIDE;
    }
    n_tiles = k5_div_ceil_u32(N, K5_BLOCK_16R8X1C_ROWS);
    k_tiles = k5_div_ceil_u32(K, K5_BLOCK_16R8X1C_K_BYTES);
    if (k5_mul_size_ovf((size_t)n_tiles, (size_t)k_tiles, &need_tiles)) {
        return K5_ERR_OVERFLOW;
    }
    if (num_tiles < need_tiles) {
        return K5_ERR_BUFFER_TOO_SMALL;
    }

    for (tn = 0u; tn < n_tiles; ++tn) {
        for (tk = 0u; tk < k_tiles; ++tk) {
            k5_status_t st = k5_b_unpack_16r8x1c_tile(
                &tiles[idx], B_out, N, K, ldb_bytes,
                tn * K5_BLOCK_16R8X1C_ROWS,
                tk * K5_BLOCK_16R8X1C_K_BYTES);
            if (st != K5_OK) {
                return st;
            }
            idx++;
        }
    }
    return K5_OK;
}

k5_status_t k5_a_pack_8r16x1c_tile(const int8_t *A_i8,
                                   uint32_t M,
                                   uint32_t K,
                                   size_t lda_bytes,
                                   uint32_t m0,
                                   uint32_t k0,
                                   uint32_t align_mode,
                                   uint64_t base_a_addr,
                                   k5_vnni_a_8r16x1c_t *out_tile) {
    k5_status_t st = K5_OK;
    size_t total_check = 0u;
    uint32_t m_local;
    uint32_t k_pair;
    k5_vnni_a_8r16x1c_t tmp;

    if (A_i8 == NULL || out_tile == NULL) {
        return K5_ERR_NULL_PTR;
    }
    if (!k5_check_2d_align_and_stride(M, K, (uint64_t)lda_bytes, base_a_addr,
                                      align_mode, K5_BLOCK_8R16X1C_ROWS,
                                      K5_BLOCK_8R16X1C_K_BYTES, &st)) {
        return st;
    }
    if (m0 >= M || k0 >= K) {
        return K5_ERR_OOB_TILE;
    }
    if (align_mode != K5_ALIGN_ANY && (k0 % 2u) != 0u) {
        return K5_ERR_BAD_ALIGN;
    }
    if (k5_mul_size_ovf((size_t)M, lda_bytes, &total_check)) {
        return K5_ERR_OVERFLOW;
    }

    for (m_local = 0u; m_local < K5_BLOCK_8R16X1C_ROWS; ++m_local) {
        for (k_pair = 0u; k_pair < K5_BLOCK_8R16X1C_COLS_U16; ++k_pair) {
            uint16_t word = 0u;
            if (m_local < (M - m0)) {
                uint32_t m_idx = m0 + m_local;
                const int8_t *row_ptr = A_i8 + ((size_t)m_idx * lda_bytes);
                uint32_t k_off0 = k_pair * 2u;
                uint32_t k_off1 = k_off0 + 1u;
                if (k_off0 < (K - k0)) {
                    word |= (uint16_t)k5_i8_to_u8(row_ptr[k0 + k_off0]);
                }
                if (k_off1 < (K - k0)) {
                    word |= (uint16_t)(((uint32_t)k5_i8_to_u8(row_ptr[k0 + k_off1])) << 8);
                }
            }
            tmp.words[m_local * K5_BLOCK_8R16X1C_COLS_U16 + k_pair] = word;
        }
    }

    {
        uint32_t idx;
        for (idx = 0u; idx < K5_BLOCK_8R16X1C_WORDS; ++idx) {
            out_tile->words[idx] = tmp.words[idx];
        }
    }
    return K5_OK;
}

k5_status_t k5_a_unpack_8r16x1c_tile(const k5_vnni_a_8r16x1c_t *tile,
                                     int8_t *A_out,
                                     uint32_t M,
                                     uint32_t K,
                                     size_t lda_bytes,
                                     uint32_t m0,
                                     uint32_t k0) {
    size_t total_check = 0u;
    uint32_t m_local;
    uint32_t k_pair;

    if (tile == NULL || A_out == NULL) {
        return K5_ERR_NULL_PTR;
    }
    if (M == 0u || K == 0u) {
        return K5_ERR_BAD_SHAPE;
    }
    if (lda_bytes < (size_t)K) {
        return K5_ERR_BAD_STRIDE;
    }
    if (m0 >= M || k0 >= K) {
        return K5_ERR_OOB_TILE;
    }
    if (k5_mul_size_ovf((size_t)M, lda_bytes, &total_check)) {
        return K5_ERR_OVERFLOW;
    }

    for (m_local = 0u; m_local < K5_BLOCK_8R16X1C_ROWS; ++m_local) {
        if (m_local >= (M - m0)) {
            break;
        }
        {
            uint32_t m_idx = m0 + m_local;
            int8_t *row_ptr = A_out + ((size_t)m_idx * lda_bytes);
            for (k_pair = 0u; k_pair < K5_BLOCK_8R16X1C_COLS_U16; ++k_pair) {
                uint16_t word = tile->words[m_local * K5_BLOCK_8R16X1C_COLS_U16 + k_pair];
                uint32_t k_off0 = k_pair * 2u;
                uint32_t k_off1 = k_off0 + 1u;
                if (k_off0 < (K - k0)) {
                    row_ptr[k0 + k_off0] = k5_u8_to_i8((uint8_t)(word & 0xFFu));
                }
                if (k_off1 < (K - k0)) {
                    row_ptr[k0 + k_off1] = k5_u8_to_i8((uint8_t)((word >> 8) & 0xFFu));
                }
            }
        }
    }
    return K5_OK;
}

/* =========================================================================
 * Symmetric Quantization & s8 x s8 -> i32 -> FP64 Reference Oracle
 * ========================================================================= */

k5_status_t k5_quant_rows_sym_i8_f64(const double *src,
                                     uint32_t rows,
                                     uint32_t K,
                                     size_t ld_src_elems,
                                     int8_t *dst_i8,
                                     size_t ld_dst_bytes,
                                     double *out_scales) {
    size_t check_sz = 0u;
    uint32_t r;
    uint32_t k;

    if (src == NULL || dst_i8 == NULL || out_scales == NULL) {
        return K5_ERR_NULL_PTR;
    }
    if (rows == 0u || K == 0u) {
        return K5_ERR_BAD_SHAPE;
    }
    if (ld_src_elems < (size_t)K || ld_dst_bytes < (size_t)K) {
        return K5_ERR_BAD_STRIDE;
    }
    if (k5_mul_size_ovf((size_t)rows, ld_src_elems, &check_sz) ||
        k5_mul_size_ovf((size_t)rows, ld_dst_bytes, &check_sz)) {
        return K5_ERR_OVERFLOW;
    }

    /* Pass 1: validate all inputs are finite before mutating dst_i8 / out_scales. */
    for (r = 0u; r < rows; ++r) {
        const double *row_src = src + ((size_t)r * ld_src_elems);
        for (k = 0u; k < K; ++k) {
            if (!k5_f64_is_finite(row_src[k])) {
                return K5_ERR_NONFINITE;
            }
        }
    }

    /* Pass 2: symmetric per-row quantization clamped to [-127, 127]. */
    for (r = 0u; r < rows; ++r) {
        const double *row_src = src + ((size_t)r * ld_src_elems);
        int8_t *row_dst = dst_i8 + ((size_t)r * ld_dst_bytes);
        double absmax = 0.0;
        double scale;
        for (k = 0u; k < K; ++k) {
            double av = k5_f64_abs(row_src[k]);
            if (av > absmax) {
                absmax = av;
            }
        }
        scale = absmax / 127.0;
        if (absmax == 0.0 || scale == 0.0 || !k5_f64_is_finite(scale)) {
            out_scales[r] = 1.0;
            for (k = 0u; k < K; ++k) {
                row_dst[k] = 0;
            }
            continue;
        }
        out_scales[r] = scale;
        for (k = 0u; k < K; ++k) {
            double scaled = row_src[k] / scale;
            int32_t q;
            if (scaled > 127.0) {
                scaled = 127.0;
            } else if (scaled < -127.0) {
                scaled = -127.0;
            }
            if (scaled >= 0.0) {
                q = (int32_t)(scaled + 0.5);
            } else {
                q = -(int32_t)((-scaled) + 0.5);
            }
            if (q > 127) {
                q = 127;
            } else if (q < -127) {
                q = -127;
            }
            row_dst[k] = (int8_t)q;
        }
    }
    return K5_OK;
}

k5_status_t k5_dot_s8s8_i64(const int8_t *a,
                            const int8_t *b,
                            uint32_t K,
                            int64_t *out_acc_i64) {
    int64_t acc = 0;
    uint32_t k;

    if (a == NULL || b == NULL || out_acc_i64 == NULL) {
        return K5_ERR_NULL_PTR;
    }
    /* Note: UINT32_MAX * 16384 = 7.03e13 << INT64_MAX (9.22e18); cannot overflow i64. */
    for (k = 0u; k < K; ++k) {
        int32_t av = (int32_t)a[k];
        int32_t bv = (int32_t)b[k];
        acc += (int64_t)(av * bv);
    }
    *out_acc_i64 = acc;
    return K5_OK;
}

k5_status_t k5_dot_s8s8_i32(const int8_t *a,
                            const int8_t *b,
                            uint32_t K,
                            uint32_t acc_mode,
                            int32_t *out_acc_i32,
                            uint32_t *out_did_sat) {
    int64_t acc = 0;
    uint32_t sat = 0u;
    int32_t val;
    k5_status_t st;

    if (a == NULL || b == NULL || out_acc_i32 == NULL) {
        return K5_ERR_NULL_PTR;
    }
    if (acc_mode != K5_ACC_FAIL_CLOSED_I32 && acc_mode != K5_ACC_SATURATE_I32) {
        return K5_ERR_INVALID_ARG;
    }
    st = k5_dot_s8s8_i64(a, b, K, &acc);
    if (st != K5_OK) {
        return st;
    }
    val = k5_i64_to_i32_sat(acc, &sat);
    if (sat != 0u && acc_mode == K5_ACC_FAIL_CLOSED_I32) {
        if (out_did_sat != NULL) {
            *out_did_sat = 1u;
        }
        return K5_ERR_INT32_OVERFLOW;
    }
    *out_acc_i32 = val;
    if (out_did_sat != NULL) {
        *out_did_sat = sat;
    }
    return K5_OK;
}

k5_status_t k5_dpas_8x8_s8s8_tile_i32(const k5_vnni_a_8r16x1c_t *a_tile,
                                      const k5_vnni_b_16r8x1c_t *b_tile,
                                      const int64_t *acc_in_i64,
                                      uint32_t acc_mode,
                                      int64_t *acc_out_i64,
                                      int32_t *acc_out_i32,
                                      uint32_t *out_sat_count) {
    int64_t tmp_i64[K5_DPAS_M * K5_DPAS_N];
    int32_t tmp_i32[K5_DPAS_M * K5_DPAS_N];
    uint32_t sat_count = 0u;
    uint32_t m_local;
    uint32_t n_local;
    uint32_t k_group;
    uint32_t i;

    if (a_tile == NULL || b_tile == NULL || acc_out_i64 == NULL) {
        return K5_ERR_NULL_PTR;
    }
    if (acc_mode != K5_ACC_FAIL_CLOSED_I32 && acc_mode != K5_ACC_SATURATE_I32) {
        return K5_ERR_INVALID_ARG;
    }

    for (m_local = 0u; m_local < K5_DPAS_M; ++m_local) {
        for (n_local = 0u; n_local < K5_DPAS_N; ++n_local) {
            uint32_t cell = m_local * K5_DPAS_N + n_local;
            int64_t acc = (acc_in_i64 != NULL) ? acc_in_i64[cell] : 0;
            int64_t delta = 0;
            uint32_t did_sat = 0u;

            for (k_group = 0u; k_group < K5_BLOCK_16R8X1C_COLS_U32; ++k_group) {
                uint32_t b_word = b_tile->words[k_group * K5_BLOCK_16R8X1C_ROWS + n_local];
                uint16_t a_pair0 = a_tile->words[m_local * K5_BLOCK_8R16X1C_COLS_U16 + (k_group * 2u)];
                uint16_t a_pair1 = a_tile->words[m_local * K5_BLOCK_8R16X1C_COLS_U16 + (k_group * 2u + 1u)];
                int32_t a0 = (int32_t)k5_u8_to_i8((uint8_t)(a_pair0 & 0xFFu));
                int32_t a1 = (int32_t)k5_u8_to_i8((uint8_t)((a_pair0 >> 8) & 0xFFu));
                int32_t a2 = (int32_t)k5_u8_to_i8((uint8_t)(a_pair1 & 0xFFu));
                int32_t a3 = (int32_t)k5_u8_to_i8((uint8_t)((a_pair1 >> 8) & 0xFFu));
                int32_t b0 = (int32_t)k5_u8_to_i8((uint8_t)(b_word & 0xFFu));
                int32_t b1 = (int32_t)k5_u8_to_i8((uint8_t)((b_word >> 8) & 0xFFu));
                int32_t b2 = (int32_t)k5_u8_to_i8((uint8_t)((b_word >> 16) & 0xFFu));
                int32_t b3 = (int32_t)k5_u8_to_i8((uint8_t)((b_word >> 24) & 0xFFu));
                delta += (int64_t)(a0 * b0 + a1 * b1 + a2 * b2 + a3 * b3);
            }

            if (delta > 0 && acc > (INT64_MAX - delta)) {
                return K5_ERR_OVERFLOW;
            }
            if (delta < 0 && acc < (INT64_MIN - delta)) {
                return K5_ERR_OVERFLOW;
            }
            acc += delta;
            tmp_i64[cell] = acc;
            tmp_i32[cell] = k5_i64_to_i32_sat(acc, &did_sat);
            if (did_sat != 0u) {
                if (acc_mode == K5_ACC_FAIL_CLOSED_I32) {
                    return K5_ERR_INT32_OVERFLOW;
                }
                sat_count++;
            }
        }
    }

    for (i = 0u; i < (K5_DPAS_M * K5_DPAS_N); ++i) {
        acc_out_i64[i] = tmp_i64[i];
        if (acc_out_i32 != NULL) {
            acc_out_i32[i] = tmp_i32[i];
        }
    }
    if (out_sat_count != NULL) {
        *out_sat_count = sat_count;
    }
    return K5_OK;
}

static int64_t k5_i64_abs_clamped(int64_t v) {
    if (v == INT64_MIN) {
        return INT64_MAX;
    }
    return (v < 0) ? -v : v;
}

k5_status_t k5_gemm_s8s8_ref_f64(const int8_t *A_i8,
                                 const int8_t *B_i8,
                                 const double *a_scale,
                                 const double *b_scale,
                                 uint32_t M,
                                 uint32_t N,
                                 uint32_t K,
                                 size_t lda_bytes,
                                 size_t ldb_bytes,
                                 size_t ldc_elems,
                                 uint32_t acc_mode,
                                 double *C_out,
                                 k5_gemm_stats_t *out_stats) {
    size_t check_sz = 0u;
    uint32_t m;
    uint32_t n;
    uint64_t sat_cells = 0u;
    int64_t min_acc = 0;
    int64_t max_acc = 0;
    int64_t max_abs = 0;
    int first = 1;

    if (A_i8 == NULL || B_i8 == NULL || a_scale == NULL || b_scale == NULL || C_out == NULL) {
        return K5_ERR_NULL_PTR;
    }
    if (M == 0u || N == 0u || K == 0u) {
        return K5_ERR_BAD_SHAPE;
    }
    if (lda_bytes < (size_t)K || ldb_bytes < (size_t)K || ldc_elems < (size_t)N) {
        return K5_ERR_BAD_STRIDE;
    }
    if (acc_mode != K5_ACC_FAIL_CLOSED_I32 && acc_mode != K5_ACC_SATURATE_I32) {
        return K5_ERR_INVALID_ARG;
    }
    if (k5_mul_size_ovf((size_t)M, lda_bytes, &check_sz) ||
        k5_mul_size_ovf((size_t)N, ldb_bytes, &check_sz) ||
        k5_mul_size_ovf((size_t)M, ldc_elems, &check_sz)) {
        return K5_ERR_OVERFLOW;
    }

    for (m = 0u; m < M; ++m) {
        if (!k5_f64_is_finite(a_scale[m])) {
            return K5_ERR_NONFINITE;
        }
    }
    for (n = 0u; n < N; ++n) {
        if (!k5_f64_is_finite(b_scale[n])) {
            return K5_ERR_NONFINITE;
        }
    }

    /* Pass 1: fail-closed check (integer overflow + finite FP64 output). */
    for (m = 0u; m < M; ++m) {
        const int8_t *row_a = A_i8 + ((size_t)m * lda_bytes);
        double as = a_scale[m];
        for (n = 0u; n < N; ++n) {
            const int8_t *row_b = B_i8 + ((size_t)n * ldb_bytes);
            int64_t acc = 0;
            uint32_t sat = 0u;
            int32_t acc32;
            double val;
            int64_t av;
            (void)k5_dot_s8s8_i64(row_a, row_b, K, &acc);
            acc32 = k5_i64_to_i32_sat(acc, &sat);
            if (sat != 0u && acc_mode == K5_ACC_FAIL_CLOSED_I32) {
                return K5_ERR_INT32_OVERFLOW;
            }
            val = ((double)acc32 * as) * b_scale[n];
            if (!k5_f64_is_finite(val)) {
                return K5_ERR_NONFINITE;
            }
            if (sat != 0u) {
                sat_cells++;
            }
            av = k5_i64_abs_clamped(acc);
            if (first) {
                min_acc = acc;
                max_acc = acc;
                max_abs = av;
                first = 0;
            } else {
                if (acc < min_acc) {
                    min_acc = acc;
                }
                if (acc > max_acc) {
                    max_acc = acc;
                }
                if (av > max_abs) {
                    max_abs = av;
                }
            }
        }
    }

    /* Pass 2: commit C_out after validation succeeded for all cells. */
    for (m = 0u; m < M; ++m) {
        const int8_t *row_a = A_i8 + ((size_t)m * lda_bytes);
        double as = a_scale[m];
        double *row_c = C_out + ((size_t)m * ldc_elems);
        for (n = 0u; n < N; ++n) {
            const int8_t *row_b = B_i8 + ((size_t)n * ldb_bytes);
            int64_t acc = 0;
            int32_t acc32;
            (void)k5_dot_s8s8_i64(row_a, row_b, K, &acc);
            acc32 = k5_i64_to_i32_sat(acc, NULL);
            row_c[n] = ((double)acc32 * as) * b_scale[n];
        }
    }

    if (out_stats != NULL) {
        out_stats->saturated_cells = sat_cells;
        out_stats->min_acc_i64 = min_acc;
        out_stats->max_acc_i64 = max_acc;
        out_stats->max_abs_acc_i64 = max_abs;
    }
    return K5_OK;
}

static k5_status_t k5_gemm_16r8x1c_pass(const int8_t *A_i8,
                                        const int8_t *B_i8,
                                        const double *a_scale,
                                        const double *b_scale,
                                        uint32_t M,
                                        uint32_t N,
                                        uint32_t K,
                                        size_t lda_bytes,
                                        size_t ldb_bytes,
                                        size_t ldc_elems,
                                        uint32_t align_mode,
                                        uint64_t base_a_addr,
                                        uint64_t base_b_addr,
                                        uint32_t acc_mode,
                                        int write_out,
                                        double *C_out,
                                        k5_gemm_stats_t *stats_out) {
    uint32_t m0;
    uint32_t n0;
    uint32_t k0;
    uint64_t sat_cells = 0u;
    int64_t min_acc = 0;
    int64_t max_acc = 0;
    int64_t max_abs = 0;
    int first = 1;

    for (m0 = 0u; m0 < M; m0 += K5_DPAS_M) {
        for (n0 = 0u; n0 < N; n0 += K5_DPAS_N) {
            int64_t acc_tile[K5_DPAS_M * K5_DPAS_N];
            uint32_t idx;
            uint32_t ml;
            uint32_t nl;

            for (idx = 0u; idx < (K5_DPAS_M * K5_DPAS_N); ++idx) {
                acc_tile[idx] = 0;
            }

            /* Tile-Inside-Loop: pack 16r8x1c B and 8r16x1c A transiently per k0 iteration. */
            for (k0 = 0u; k0 < K; k0 += K5_DPAS_K_I8) {
                k5_vnni_a_8r16x1c_t a_tile;
                k5_vnni_b_16r8x1c_t b_tile;
                k5_status_t st;

                st = k5_b_pack_16r8x1c_tile(B_i8, N, K, ldb_bytes, n0, k0,
                                            align_mode, base_b_addr, &b_tile);
                if (st != K5_OK) {
                    return st;
                }
                st = k5_a_pack_8r16x1c_tile(A_i8, M, K, lda_bytes, m0, k0,
                                            align_mode, base_a_addr, &a_tile);
                if (st != K5_OK) {
                    return st;
                }
                st = k5_dpas_8x8_s8s8_tile_i32(&a_tile, &b_tile, acc_tile,
                                               K5_ACC_SATURATE_I32,
                                               acc_tile, NULL, NULL);
                if (st != K5_OK) {
                    return st;
                }
            }

            for (ml = 0u; ml < K5_DPAS_M && ml < (M - m0); ++ml) {
                uint32_t gm = m0 + ml;
                double as = a_scale[gm];
                double *row_c = C_out + ((size_t)gm * ldc_elems);
                for (nl = 0u; nl < K5_DPAS_N && nl < (N - n0); ++nl) {
                    uint32_t gn = n0 + nl;
                    int64_t acc = acc_tile[ml * K5_DPAS_N + nl];
                    uint32_t sat = 0u;
                    int32_t acc32 = k5_i64_to_i32_sat(acc, &sat);
                    double val;

                    if (sat != 0u && acc_mode == K5_ACC_FAIL_CLOSED_I32) {
                        return K5_ERR_INT32_OVERFLOW;
                    }
                    val = ((double)acc32 * as) * b_scale[gn];
                    if (!k5_f64_is_finite(val)) {
                        return K5_ERR_NONFINITE;
                    }
                    if (write_out) {
                        row_c[gn] = val;
                    } else {
                        int64_t av = k5_i64_abs_clamped(acc);
                        if (sat != 0u) {
                            sat_cells++;
                        }
                        if (first) {
                            min_acc = acc;
                            max_acc = acc;
                            max_abs = av;
                            first = 0;
                        } else {
                            if (acc < min_acc) {
                                min_acc = acc;
                            }
                            if (acc > max_acc) {
                                max_acc = acc;
                            }
                            if (av > max_abs) {
                                max_abs = av;
                            }
                        }
                    }
                }
            }
        }
    }

    if (!write_out && stats_out != NULL) {
        stats_out->saturated_cells = sat_cells;
        stats_out->min_acc_i64 = min_acc;
        stats_out->max_acc_i64 = max_acc;
        stats_out->max_abs_acc_i64 = max_abs;
    }
    return K5_OK;
}

k5_status_t k5_gemm_s8s8_16r8x1c_f64(const int8_t *A_i8,
                                     const int8_t *B_i8,
                                     const double *a_scale,
                                     const double *b_scale,
                                     uint32_t M,
                                     uint32_t N,
                                     uint32_t K,
                                     size_t lda_bytes,
                                     size_t ldb_bytes,
                                     size_t ldc_elems,
                                     uint32_t align_mode,
                                     uint64_t base_a_addr,
                                     uint64_t base_b_addr,
                                     uint32_t acc_mode,
                                     double *C_out,
                                     k5_gemm_stats_t *out_stats) {
    k5_status_t st = K5_OK;
    k5_gemm_stats_t stats;
    size_t check_sz = 0u;
    uint32_t m;
    uint32_t n;

    if (A_i8 == NULL || B_i8 == NULL || a_scale == NULL || b_scale == NULL || C_out == NULL) {
        return K5_ERR_NULL_PTR;
    }
    if (!k5_check_2d_align_and_stride(M, K, (uint64_t)lda_bytes, base_a_addr,
                                      align_mode, K5_L512_WG_TILE_M, K5_DPAS_K_I8, &st)) {
        return st;
    }
    if (!k5_check_2d_align_and_stride(N, K, (uint64_t)ldb_bytes, base_b_addr,
                                      align_mode, K5_L512_WG_TILE_N, K5_DPAS_K_I8, &st)) {
        return st;
    }
    if (ldc_elems < (size_t)N) {
        return K5_ERR_BAD_STRIDE;
    }
    if (acc_mode != K5_ACC_FAIL_CLOSED_I32 && acc_mode != K5_ACC_SATURATE_I32) {
        return K5_ERR_INVALID_ARG;
    }
    if (k5_mul_size_ovf((size_t)M, lda_bytes, &check_sz) ||
        k5_mul_size_ovf((size_t)N, ldb_bytes, &check_sz) ||
        k5_mul_size_ovf((size_t)M, ldc_elems, &check_sz)) {
        return K5_ERR_OVERFLOW;
    }
    for (m = 0u; m < M; ++m) {
        if (!k5_f64_is_finite(a_scale[m])) {
            return K5_ERR_NONFINITE;
        }
    }
    for (n = 0u; n < N; ++n) {
        if (!k5_f64_is_finite(b_scale[n])) {
            return K5_ERR_NONFINITE;
        }
    }

    stats.saturated_cells = 0u;
    stats.min_acc_i64 = 0;
    stats.max_acc_i64 = 0;
    stats.max_abs_acc_i64 = 0;

    st = k5_gemm_16r8x1c_pass(A_i8, B_i8, a_scale, b_scale, M, N, K,
                              lda_bytes, ldb_bytes, ldc_elems, align_mode,
                              base_a_addr, base_b_addr, acc_mode, 0, C_out, &stats);
    if (st != K5_OK) {
        return st;
    }
    st = k5_gemm_16r8x1c_pass(A_i8, B_i8, a_scale, b_scale, M, N, K,
                              lda_bytes, ldb_bytes, ldc_elems, align_mode,
                              base_a_addr, base_b_addr, acc_mode, 1, C_out, NULL);
    if (st != K5_OK) {
        return st;
    }
    if (out_stats != NULL) {
        *out_stats = stats;
    }
    return K5_OK;
}

/* =========================================================================
 * IKCVEC2 Binary Vector Pack Parser & Zero-Heap Verifier
 * ========================================================================= */

k5_status_t k5_vec_parse_header(const uint8_t *blob,
                                size_t blob_bytes,
                                uint32_t expected_pack_id,
                                k5_vec_pack_hdr_t *out_hdr) {
    static const uint8_t magic[K5_VEC_MAGIC_BYTES] = {
        'I', 'K', 'C', 'V', 'E', 'C', '2', '\0'
    };
    uint8_t tmp[K5_VEC_HDR_BYTES];
    uint32_t i;
    uint32_t got_crc;
    uint32_t calc_crc;
    k5_vec_pack_hdr_t h;
    uint64_t toc_bytes = 0u;
    uint64_t total_check = 0u;

    if (blob == NULL || out_hdr == NULL) {
        return K5_ERR_NULL_PTR;
    }
    if (blob_bytes < (size_t)K5_VEC_HDR_BYTES) {
        return K5_ERR_VEC_BAD_FORMAT;
    }
    for (i = 0u; i < K5_VEC_MAGIC_BYTES; ++i) {
        if (blob[i] != magic[i]) {
            return K5_ERR_VEC_BAD_MAGIC;
        }
    }
    for (i = 0u; i < K5_VEC_HDR_BYTES; ++i) {
        tmp[i] = blob[i];
    }
    got_crc = k5_rd_u32_le(tmp + 28u);
    k5_wr_u32_le(tmp + 28u, 0u);
    calc_crc = k5_crc32c(0u, tmp, K5_VEC_HDR_BYTES);
    if (calc_crc != got_crc) {
        return K5_ERR_VEC_BAD_CRC;
    }

    h.version = k5_rd_u32_le(blob + 8u);
    h.endian_tag = k5_rd_u32_le(blob + 12u);
    h.pack_id = k5_rd_u32_le(blob + 16u);
    h.num_cases = k5_rd_u32_le(blob + 20u);
    h.flags = k5_rd_u32_le(blob + 24u);
    h.header_crc32c = got_crc;
    h.payload_bytes = k5_rd_u64_le(blob + 32u);
    h.toc_offset = k5_rd_u64_le(blob + 40u);

    if (h.version != K5_VEC_VERSION || h.endian_tag != K5_VEC_ENDIAN_TAG) {
        return K5_ERR_VEC_BAD_FORMAT;
    }
    if (expected_pack_id != 0u && h.pack_id != expected_pack_id) {
        return K5_ERR_VEC_BAD_FORMAT;
    }
    for (i = 48u; i < K5_VEC_HDR_BYTES; ++i) {
        if (blob[i] != 0u) {
            return K5_ERR_VEC_BAD_FORMAT;
        }
    }
    if (k5_add_u64_ovf((uint64_t)K5_VEC_HDR_BYTES, h.payload_bytes, &total_check) ||
        total_check != (uint64_t)blob_bytes) {
        return K5_ERR_VEC_BAD_FORMAT;
    }
    if ((h.toc_offset % (uint64_t)K5_VEC_ALIGN_BYTES) != 0u ||
        h.toc_offset < (uint64_t)K5_VEC_HDR_BYTES) {
        return K5_ERR_VEC_BAD_FORMAT;
    }
    if (k5_mul_u64_ovf((uint64_t)h.num_cases, (uint64_t)K5_VEC_CASE_BYTES, &toc_bytes) ||
        !k5_check_range_u64((uint64_t)blob_bytes, h.toc_offset, toc_bytes)) {
        return K5_ERR_VEC_BAD_FORMAT;
    }

    out_hdr->version = h.version;
    out_hdr->endian_tag = h.endian_tag;
    out_hdr->pack_id = h.pack_id;
    out_hdr->num_cases = h.num_cases;
    out_hdr->flags = h.flags;
    out_hdr->header_crc32c = h.header_crc32c;
    out_hdr->payload_bytes = h.payload_bytes;
    out_hdr->toc_offset = h.toc_offset;
    return K5_OK;
}

k5_status_t k5_vec_parse_case(const uint8_t *blob,
                              size_t blob_bytes,
                              const k5_vec_pack_hdr_t *hdr,
                              uint32_t case_idx,
                              k5_vec_case_entry_t *out_case) {
    uint64_t entry_off = 0u;
    const uint8_t *p;
    k5_vec_case_entry_t c;
    uint32_t reserved;

    if (blob == NULL || hdr == NULL || out_case == NULL) {
        return K5_ERR_NULL_PTR;
    }
    if (case_idx >= hdr->num_cases) {
        return K5_ERR_OOB_TILE;
    }
    if (k5_add_u64_ovf(hdr->toc_offset, (uint64_t)case_idx * (uint64_t)K5_VEC_CASE_BYTES, &entry_off) ||
        !k5_check_range_u64((uint64_t)blob_bytes, entry_off, (uint64_t)K5_VEC_CASE_BYTES)) {
        return K5_ERR_VEC_BAD_FORMAT;
    }

    p = blob + (size_t)entry_off;
    c.case_id = k5_rd_u32_le(p + 0u);
    c.op = k5_rd_u32_le(p + 4u);
    c.expected_status = k5_rd_i32_le(p + 8u);
    c.shape_flags = k5_rd_u32_le(p + 12u);
    c.desc_offset = k5_rd_u64_le(p + 16u);
    c.input_offset = k5_rd_u64_le(p + 24u);
    c.input_bytes = k5_rd_u64_le(p + 32u);
    c.golden_offset = k5_rd_u64_le(p + 40u);
    c.golden_bytes = k5_rd_u64_le(p + 48u);
    c.golden_crc32c = k5_rd_u32_le(p + 56u);
    reserved = k5_rd_u32_le(p + 60u);

    if (reserved != 0u) {
        return K5_ERR_VEC_BAD_FORMAT;
    }
    if ((c.desc_offset % (uint64_t)K5_VEC_ALIGN_BYTES) != 0u ||
        (c.input_offset % (uint64_t)K5_VEC_ALIGN_BYTES) != 0u ||
        (c.golden_offset % (uint64_t)K5_VEC_ALIGN_BYTES) != 0u) {
        return K5_ERR_VEC_BAD_FORMAT;
    }
    if (!k5_check_range_u64((uint64_t)blob_bytes, c.input_offset, c.input_bytes) ||
        !k5_check_range_u64((uint64_t)blob_bytes, c.golden_offset, c.golden_bytes)) {
        return K5_ERR_VEC_BAD_FORMAT;
    }
    if (c.golden_bytes > 0u) {
        uint32_t g_crc = k5_crc32c(0u, blob + (size_t)c.golden_offset, (size_t)c.golden_bytes);
        if (g_crc != c.golden_crc32c) {
            return K5_ERR_VEC_BAD_CRC;
        }
    } else if (c.golden_crc32c != 0u) {
        return K5_ERR_VEC_BAD_CRC;
    }

    out_case->case_id = c.case_id;
    out_case->op = c.op;
    out_case->expected_status = c.expected_status;
    out_case->shape_flags = c.shape_flags;
    out_case->desc_offset = c.desc_offset;
    out_case->input_offset = c.input_offset;
    out_case->input_bytes = c.input_bytes;
    out_case->golden_offset = c.golden_offset;
    out_case->golden_bytes = c.golden_bytes;
    out_case->golden_crc32c = c.golden_crc32c;
    return K5_OK;
}

static k5_status_t k5_vec_run_pack_16r8x1c(const uint8_t *blob,
                                           size_t blob_bytes,
                                           const k5_vec_case_entry_t *c,
                                           int8_t *scratch_i8,
                                           size_t scratch_i8_cap) {
    const uint8_t *d;
    const uint8_t *inp;
    const uint8_t *gold;
    uint32_t N, K, n0, k0, align_mode;
    uint64_t ldb_bytes, base_b_addr;
    uint64_t need_in = 0u;
    k5_vnni_b_16r8x1c_t tile;
    k5_status_t st;
    uint32_t i;

    if (!k5_check_range_u64((uint64_t)blob_bytes, c->desc_offset, 64ULL)) {
        return K5_ERR_VEC_BAD_FORMAT;
    }
    d = blob + (size_t)c->desc_offset;
    N = k5_rd_u32_le(d + 0u);
    K = k5_rd_u32_le(d + 4u);
    n0 = k5_rd_u32_le(d + 8u);
    k0 = k5_rd_u32_le(d + 12u);
    align_mode = k5_rd_u32_le(d + 16u);
    ldb_bytes = k5_rd_u64_le(d + 24u);
    base_b_addr = k5_rd_u64_le(d + 32u);

    inp = blob + (size_t)c->input_offset;
    gold = blob + (size_t)c->golden_offset;

    if (c->expected_status == (int32_t)K5_OK) {
        if (k5_mul_u64_ovf((uint64_t)N, ldb_bytes, &need_in) || c->input_bytes < need_in) {
            return K5_ERR_VEC_BAD_FORMAT;
        }
        if (c->golden_bytes != (uint64_t)K5_BLOCK_16R8X1C_BYTES) {
            return K5_ERR_VEC_BAD_FORMAT;
        }
    }

    st = k5_b_pack_16r8x1c_tile((const int8_t *)inp, N, K, (size_t)ldb_bytes,
                                n0, k0, align_mode, base_b_addr, &tile);
    if ((int32_t)st != c->expected_status) {
        return K5_ERR_VEC_MISMATCH;
    }
    if (st != K5_OK) {
        return K5_OK;
    }

    for (i = 0u; i < K5_BLOCK_16R8X1C_WORDS; ++i) {
        uint32_t exp_w = k5_rd_u32_le(gold + (size_t)i * 4u);
        if (tile.words[i] != exp_w) {
            return K5_ERR_VEC_MISMATCH;
        }
    }

    /* Round-trip unpack check over valid region using caller scratch buffer. */
    if ((uint64_t)scratch_i8_cap < need_in) {
        return K5_ERR_BUFFER_TOO_SMALL;
    }
    {
        size_t z;
        uint32_t nl;
        uint32_t kl;
        for (z = 0u; z < (size_t)need_in; ++z) {
            scratch_i8[z] = 0;
        }
        st = k5_b_unpack_16r8x1c_tile(&tile, scratch_i8, N, K, (size_t)ldb_bytes, n0, k0);
        if (st != K5_OK) {
            return st;
        }
        for (nl = 0u; nl < K5_BLOCK_16R8X1C_ROWS && nl < (N - n0); ++nl) {
            size_t row_off = (size_t)(n0 + nl) * (size_t)ldb_bytes;
            for (kl = 0u; kl < K5_BLOCK_16R8X1C_K_BYTES && kl < (K - k0); ++kl) {
                int8_t orig = ((const int8_t *)inp)[row_off + (size_t)(k0 + kl)];
                int8_t got = scratch_i8[row_off + (size_t)(k0 + kl)];
                int8_t ext = 0;
                if (got != orig) {
                    return K5_ERR_VEC_MISMATCH;
                }
                if (k5_b_extract_i8_16r8x1c(&tile, nl, kl, &ext) != K5_OK || ext != orig) {
                    return K5_ERR_VEC_MISMATCH;
                }
            }
        }
    }
    return K5_OK;
}

static k5_status_t k5_vec_run_dot(const uint8_t *blob,
                                  size_t blob_bytes,
                                  const k5_vec_case_entry_t *c) {
    const uint8_t *d;
    const uint8_t *inp;
    const uint8_t *gold;
    uint32_t K, acc_mode, did_sat = 0u;
    uint64_t need_in = 0u;
    int32_t acc_i32 = 0;
    int64_t acc_i64 = 0;
    k5_status_t st;

    if (!k5_check_range_u64((uint64_t)blob_bytes, c->desc_offset, 64ULL)) {
        return K5_ERR_VEC_BAD_FORMAT;
    }
    d = blob + (size_t)c->desc_offset;
    K = k5_rd_u32_le(d + 0u);
    acc_mode = k5_rd_u32_le(d + 4u);

    if (k5_mul_u64_ovf((uint64_t)K, 2ULL, &need_in) || c->input_bytes != need_in) {
        return K5_ERR_VEC_BAD_FORMAT;
    }
    inp = blob + (size_t)c->input_offset;
    gold = blob + (size_t)c->golden_offset;

    st = k5_dot_s8s8_i32((const int8_t *)inp, (const int8_t *)(inp + (size_t)K),
                         K, acc_mode, &acc_i32, &did_sat);
    if ((int32_t)st != c->expected_status) {
        return K5_ERR_VEC_MISMATCH;
    }
    if (st != K5_OK) {
        return K5_OK;
    }
    if (c->golden_bytes != 16ULL) {
        return K5_ERR_VEC_BAD_FORMAT;
    }
    if (k5_dot_s8s8_i64((const int8_t *)inp, (const int8_t *)(inp + (size_t)K),
                        K, &acc_i64) != K5_OK) {
        return K5_ERR_VEC_MISMATCH;
    }
    {
        int32_t exp_i32 = k5_rd_i32_le(gold + 0u);
        uint32_t exp_sat = k5_rd_u32_le(gold + 4u);
        uint64_t exp_i64_bits = k5_rd_u64_le(gold + 8u);
        if (acc_i32 != exp_i32 || did_sat != exp_sat || (uint64_t)acc_i64 != exp_i64_bits) {
            return K5_ERR_VEC_MISMATCH;
        }
    }
    return K5_OK;
}

static k5_status_t k5_vec_run_gemm(const uint8_t *blob,
                                   size_t blob_bytes,
                                   const k5_vec_case_entry_t *c,
                                   double *scratch_f64,
                                   size_t scratch_f64_cap) {
    const uint8_t *d;
    const uint8_t *inp;
    const uint8_t *gold;
    uint32_t M, N, K, align_mode, acc_mode;
    uint64_t lda_bytes, ldb_bytes, ldc_elems, base_a_addr, base_b_addr;
    uint64_t a_raw = 0u, a_al = 0u, b_raw = 0u, b_al = 0u;
    uint64_t as_bytes = 0u, bs_bytes = 0u, need_in = 0u;
    uint64_t off_b = 0u, off_as = 0u, off_bs = 0u;
    uint64_t out_cells = 0u;
    k5_status_t st_ref;
    k5_status_t st_tile;
    uint32_t m, n;

    if (!k5_check_range_u64((uint64_t)blob_bytes, c->desc_offset, 64ULL)) {
        return K5_ERR_VEC_BAD_FORMAT;
    }
    d = blob + (size_t)c->desc_offset;
    M = k5_rd_u32_le(d + 0u);
    N = k5_rd_u32_le(d + 4u);
    K = k5_rd_u32_le(d + 8u);
    align_mode = k5_rd_u32_le(d + 12u);
    acc_mode = k5_rd_u32_le(d + 16u);
    lda_bytes = k5_rd_u64_le(d + 24u);
    ldb_bytes = k5_rd_u64_le(d + 32u);
    ldc_elems = k5_rd_u64_le(d + 40u);
    base_a_addr = k5_rd_u64_le(d + 48u);
    base_b_addr = k5_rd_u64_le(d + 56u);

    if (k5_mul_u64_ovf((uint64_t)M, lda_bytes, &a_raw) ||
        k5_align_up_u64(a_raw, 8ULL, &a_al) ||
        k5_mul_u64_ovf((uint64_t)N, ldb_bytes, &b_raw) ||
        k5_align_up_u64(b_raw, 8ULL, &b_al) ||
        k5_mul_u64_ovf((uint64_t)M, 8ULL, &as_bytes) ||
        k5_mul_u64_ovf((uint64_t)N, 8ULL, &bs_bytes) ||
        k5_add_u64_ovf(a_al, b_al, &off_as) ||
        k5_add_u64_ovf(off_as, as_bytes, &off_bs) ||
        k5_add_u64_ovf(off_bs, bs_bytes, &need_in)) {
        return K5_ERR_OVERFLOW;
    }
    off_b = a_al;
    if (c->input_bytes < need_in) {
        return K5_ERR_VEC_BAD_FORMAT;
    }
    if (k5_mul_u64_ovf((uint64_t)M, ldc_elems, &out_cells) ||
        out_cells > (uint64_t)scratch_f64_cap) {
        return K5_ERR_BUFFER_TOO_SMALL;
    }

    inp = blob + (size_t)c->input_offset;
    gold = blob + (size_t)c->golden_offset;

    /* Copy scales safely (zero unaligned double UB) into scratch tail? Use stack cap or check! */
    {
        uint64_t need_scales = (uint64_t)M + (uint64_t)N;
        uint64_t need_total = 0u;
        double *a_sc;
        double *b_sc;
        double *c_ref;
        uint32_t i;

        /* Need C_out [out_cells] + a_scale [M] + b_scale [N] in scratch_f64. */
        if (k5_add_u64_ovf(out_cells, need_scales, &need_total) ||
            need_total > (uint64_t)scratch_f64_cap) {
            return K5_ERR_BUFFER_TOO_SMALL;
        }
        c_ref = scratch_f64;
        a_sc = scratch_f64 + (size_t)out_cells;
        b_sc = a_sc + (size_t)M;
        for (i = 0u; i < M; ++i) {
            a_sc[i] = k5_rd_f64_le(inp + (size_t)off_as + (size_t)i * 8u);
        }
        for (i = 0u; i < N; ++i) {
            b_sc[i] = k5_rd_f64_le(inp + (size_t)off_bs + (size_t)i * 8u);
        }

        st_tile = k5_gemm_s8s8_16r8x1c_f64(
            (const int8_t *)inp,
            (const int8_t *)(inp + (size_t)off_b),
            a_sc, b_sc, M, N, K,
            (size_t)lda_bytes, (size_t)ldb_bytes, (size_t)ldc_elems,
            align_mode, base_a_addr, base_b_addr, acc_mode,
            c_ref, NULL);
        if ((int32_t)st_tile != c->expected_status) {
            return K5_ERR_VEC_MISMATCH;
        }
        if (st_tile != K5_OK) {
            return K5_OK;
        }

        if (c->golden_bytes != (uint64_t)M * (uint64_t)N * 8ULL) {
            return K5_ERR_VEC_BAD_FORMAT;
        }
        for (m = 0u; m < M; ++m) {
            for (n = 0u; n < N; ++n) {
                uint64_t got_bits = k5_f64_to_bits(c_ref[(size_t)m * (size_t)ldc_elems + (size_t)n]);
                uint64_t exp_bits = k5_rd_u64_le(gold + ((size_t)m * (size_t)N + (size_t)n) * 8u);
                if (got_bits != exp_bits) {
                    return K5_ERR_VEC_MISMATCH;
                }
            }
        }

        /* Cross-check naive reference GEMM produces identical bits. */
        st_ref = k5_gemm_s8s8_ref_f64(
            (const int8_t *)inp,
            (const int8_t *)(inp + (size_t)off_b),
            a_sc, b_sc, M, N, K,
            (size_t)lda_bytes, (size_t)ldb_bytes, (size_t)ldc_elems,
            acc_mode, c_ref, NULL);
        if (st_ref != K5_OK) {
            return K5_ERR_VEC_MISMATCH;
        }
        for (m = 0u; m < M; ++m) {
            for (n = 0u; n < N; ++n) {
                uint64_t got_bits = k5_f64_to_bits(c_ref[(size_t)m * (size_t)ldc_elems + (size_t)n]);
                uint64_t exp_bits = k5_rd_u64_le(gold + ((size_t)m * (size_t)N + (size_t)n) * 8u);
                if (got_bits != exp_bits) {
                    return K5_ERR_VEC_MISMATCH;
                }
            }
        }
    }
    return K5_OK;
}

static k5_status_t k5_vec_run_tile_map(const uint8_t *blob,
                                       size_t blob_bytes,
                                       const k5_vec_case_entry_t *c) {
    const uint8_t *d;
    const uint8_t *gold;
    k5_tile_map_req_t req;
    k5_tile_map_out_t out;
    k5_status_t st;
    uint32_t vals[17];
    uint32_t i;

    if (!k5_check_range_u64((uint64_t)blob_bytes, c->desc_offset, 128ULL)) {
        return K5_ERR_VEC_BAD_FORMAT;
    }
    d = blob + (size_t)c->desc_offset;
    req.target = k5_rd_u32_le(d + 0u);
    req.M = k5_rd_u32_le(d + 4u);
    req.N = k5_rd_u32_le(d + 8u);
    req.K = k5_rd_u32_le(d + 12u);
    req.group_size_m = k5_rd_u32_le(d + 16u);
    req.sg_m_count = k5_rd_u32_le(d + 20u);
    req.sg_n_count = k5_rd_u32_le(d + 24u);
    req.wg_size = k5_rd_u32_le(d + 28u);
    req.simd_size = k5_rd_u32_le(d + 32u);
    req.grf_size = k5_rd_u32_le(d + 36u);
    req.pid = k5_rd_u32_le(d + 40u);
    req.sg_id = k5_rd_u32_le(d + 44u);
    req.align_mode = k5_rd_u32_le(d + 48u);
    req.lda_bytes = k5_rd_u64_le(d + 56u);
    req.ldb_bytes = k5_rd_u64_le(d + 64u);
    req.ldc_elems = k5_rd_u64_le(d + 72u);
    req.base_a_addr = k5_rd_u64_le(d + 80u);
    req.base_b_addr = k5_rd_u64_le(d + 88u);
    req.base_c_addr = k5_rd_u64_le(d + 96u);

    st = k5_tile_map(&req, &out);
    if ((int32_t)st != c->expected_status) {
        return K5_ERR_VEC_MISMATCH;
    }
    if (st != K5_OK) {
        return K5_OK;
    }
    if (c->golden_bytes != 68ULL) {
        return K5_ERR_VEC_BAD_FORMAT;
    }
    gold = blob + (size_t)c->golden_offset;
    vals[0] = out.num_m_tiles;
    vals[1] = out.num_n_tiles;
    vals[2] = out.total_wgs;
    vals[3] = out.tile_m;
    vals[4] = out.tile_n;
    vals[5] = out.sg_m;
    vals[6] = out.sg_n;
    vals[7] = out.m0;
    vals[8] = out.n0;
    vals[9] = out.valid_m;
    vals[10] = out.valid_n;
    vals[11] = out.is_tail_m;
    vals[12] = out.is_tail_n;
    vals[13] = out.wave_slots;
    vals[14] = out.k_fold_suggested;
    vals[15] = out.acc_grfs_per_sg;
    vals[16] = out.headroom_grfs_per_sg;
    for (i = 0u; i < 17u; ++i) {
        if (vals[i] != k5_rd_u32_le(gold + (size_t)i * 4u)) {
            return K5_ERR_VEC_MISMATCH;
        }
    }
    return K5_OK;
}

static k5_status_t k5_vec_run_guard_check(const uint8_t *blob,
                                          size_t blob_bytes,
                                          const k5_vec_case_entry_t *c) {
    const uint8_t *d;
    const uint8_t *gold;
    k5_kernel_desc_t desc;
    k5_guard_report_t rep;
    uint32_t launch_wgs;
    k5_status_t st;

    if (!k5_check_range_u64((uint64_t)blob_bytes, c->desc_offset, 128ULL)) {
        return K5_ERR_VEC_BAD_FORMAT;
    }
    d = blob + (size_t)c->desc_offset;
    desc.target = k5_rd_u32_le(d + 0u);
    desc.grf_size = k5_rd_u32_le(d + 4u);
    desc.simd_size = k5_rd_u32_le(d + 8u);
    desc.wg_size = k5_rd_u32_le(d + 12u);
    desc.num_sg = k5_rd_u32_le(d + 16u);
    desc.sg_m_count = k5_rd_u32_le(d + 20u);
    desc.sg_n_count = k5_rd_u32_le(d + 24u);
    desc.slm_bytes = k5_rd_u32_le(d + 28u);
    desc.spill_bytes = k5_rd_u32_le(d + 32u);
    desc.private_bytes = k5_rd_u32_le(d + 36u);
    desc.scratch_bytes = k5_rd_u32_le(d + 40u);
    launch_wgs = k5_rd_u32_le(d + 44u);
    desc.extra_weight_vram_bytes = k5_rd_u64_le(d + 48u);
    desc.uses_short_a_operand = k5_rd_u32_le(d + 56u);
    desc.uses_w4a4 = k5_rd_u32_le(d + 60u);
    desc.uses_fp64_spv = k5_rd_u32_le(d + 64u);

    st = k5_validate_kernel_desc(&desc, launch_wgs, &rep);
    if ((int32_t)st != c->expected_status || rep.status != c->expected_status) {
        return K5_ERR_VEC_MISMATCH;
    }
    if (c->golden_bytes != 28ULL) {
        return K5_ERR_VEC_BAD_FORMAT;
    }
    gold = blob + (size_t)c->golden_offset;
    if (rep.status != k5_rd_i32_le(gold + 0u) ||
        rep.ze_hazard_code != k5_rd_u32_le(gold + 4u) ||
        rep.threads_per_xc != k5_rd_u32_le(gold + 8u) ||
        rep.wave_slots != k5_rd_u32_le(gold + 12u) ||
        rep.acc_grfs_per_sg != k5_rd_u32_le(gold + 16u) ||
        rep.headroom_grfs_per_sg != k5_rd_u32_le(gold + 20u) ||
        rep.k_fold_suggested != k5_rd_u32_le(gold + 24u)) {
        return K5_ERR_VEC_MISMATCH;
    }
    return K5_OK;
}

k5_status_t k5_vec_verify_pack(const uint8_t *blob,
                               size_t blob_bytes,
                               uint32_t expected_pack_id,
                               double *scratch_f64,
                               size_t scratch_f64_cap,
                               int8_t *scratch_i8,
                               size_t scratch_i8_cap,
                               k5_vec_report_t *out_report) {
    k5_vec_pack_hdr_t hdr;
    k5_vec_report_t rep;
    k5_status_t st;
    uint32_t i;

    if (blob == NULL || out_report == NULL) {
        return K5_ERR_NULL_PTR;
    }
    if (scratch_f64 == NULL && scratch_f64_cap != 0u) {
        return K5_ERR_NULL_PTR;
    }
    if (scratch_i8 == NULL && scratch_i8_cap != 0u) {
        return K5_ERR_NULL_PTR;
    }

    rep.cases_total = 0u;
    rep.cases_passed = 0u;
    rep.positive_cases = 0u;
    rep.negative_cases = 0u;
    rep.first_failed_case_id = 0u;
    rep.first_error_status = (int32_t)K5_OK;

    st = k5_vec_parse_header(blob, blob_bytes, expected_pack_id, &hdr);
    if (st != K5_OK) {
        rep.first_error_status = (int32_t)st;
        *out_report = rep;
        return st;
    }
    rep.cases_total = hdr.num_cases;

    for (i = 0u; i < hdr.num_cases; ++i) {
        k5_vec_case_entry_t c;
        c.case_id = i;
        st = k5_vec_parse_case(blob, blob_bytes, &hdr, i, &c);
        if (st == K5_OK) {
            if (c.expected_status == (int32_t)K5_OK) {
                rep.positive_cases++;
            } else {
                rep.negative_cases++;
            }
            switch (c.op) {
                case K5_VEC_OP_PACK_16R8X1C:
                    st = k5_vec_run_pack_16r8x1c(blob, blob_bytes, &c,
                                                 scratch_i8, scratch_i8_cap);
                    break;
                case K5_VEC_OP_DOT_S8S8_I32:
                    st = k5_vec_run_dot(blob, blob_bytes, &c);
                    break;
                case K5_VEC_OP_GEMM_S8S8_F64:
                    st = k5_vec_run_gemm(blob, blob_bytes, &c,
                                         scratch_f64, scratch_f64_cap);
                    break;
                case K5_VEC_OP_TILE_MAP:
                    st = k5_vec_run_tile_map(blob, blob_bytes, &c);
                    break;
                case K5_VEC_OP_GUARD_CHECK:
                    st = k5_vec_run_guard_check(blob, blob_bytes, &c);
                    break;
                default:
                    st = K5_ERR_VEC_BAD_FORMAT;
                    break;
            }
        }
        if (st == K5_OK) {
            rep.cases_passed++;
        } else if (rep.first_error_status == (int32_t)K5_OK) {
            rep.first_failed_case_id = c.case_id;
            rep.first_error_status = (int32_t)st;
        }
    }

    *out_report = rep;
    return (rep.first_error_status == (int32_t)K5_OK)
               ? K5_OK
               : (k5_status_t)rep.first_error_status;
}
