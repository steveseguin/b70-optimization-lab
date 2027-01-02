/* SPDX-License-Identifier: MIT-0 */
/*
 * hybrid_wc_ring.c — Pure ISO C99 zero-heap reference implementation for H1:
 * Cross-vendor Tier-A ping-pong WC double-buffered ring.
 */

#include "hybrid_wc_ring.h"

#include <float.h>
#include <limits.h>
#include <string.h>

/* Verify IEEE-754 binary32 representation at compile time */
typedef char hwcr_chk_flt_radix[(FLT_RADIX == 2) ? 1 : -1];
typedef char hwcr_chk_flt_mant[(FLT_MANT_DIG == 24) ? 1 : -1];
typedef char hwcr_chk_flt_max_exp[(FLT_MAX_EXP == 128) ? 1 : -1];
typedef char hwcr_chk_flt_min_exp[(FLT_MIN_EXP == -125) ? 1 : -1];

/* =========================================================================
 * Atomic wrapper helpers (3 compile-time modes)
 * ========================================================================= */
#if HWCR_USE_C11_ATOMICS

static uint32_t hwcr_aload_u32_sc(const hwcr_atomic_u32_t *p) {
    return atomic_load_explicit(p, memory_order_seq_cst);
}
static void hwcr_astore_u32_sc(hwcr_atomic_u32_t *p, uint32_t v) {
    atomic_store_explicit(p, v, memory_order_seq_cst);
}
static uint32_t hwcr_aload_u32_acq(const hwcr_atomic_u32_t *p) {
    return atomic_load_explicit(p, memory_order_acquire);
}
static void hwcr_astore_u32_rel(hwcr_atomic_u32_t *p, uint32_t v) {
    atomic_store_explicit(p, v, memory_order_release);
}
static void hwcr_astore_u32_rlx(hwcr_atomic_u32_t *p, uint32_t v) {
    atomic_store_explicit(p, v, memory_order_relaxed);
}
static uint64_t hwcr_aload_u64_acq(const hwcr_atomic_u64_t *p) {
    return atomic_load_explicit(p, memory_order_acquire);
}
static void hwcr_astore_u64_rel(hwcr_atomic_u64_t *p, uint64_t v) {
    atomic_store_explicit(p, v, memory_order_release);
}
static void hwcr_astore_u64_rlx(hwcr_atomic_u64_t *p, uint64_t v) {
    atomic_store_explicit(p, v, memory_order_relaxed);
}
static void hwcr_fence_rel(void) {
#if !defined(__SANITIZE_THREAD__)
    atomic_thread_fence(memory_order_release);
#endif
}
static void hwcr_fence_sc(void) {
#if !defined(__SANITIZE_THREAD__)
    atomic_thread_fence(memory_order_seq_cst);
#endif
}

#elif HWCR_USE_BUILTIN_ATOMICS

static uint32_t hwcr_aload_u32_sc(const hwcr_atomic_u32_t *p) {
    return __atomic_load_n(p, __ATOMIC_SEQ_CST);
}
static void hwcr_astore_u32_sc(hwcr_atomic_u32_t *p, uint32_t v) {
    __atomic_store_n(p, v, __ATOMIC_SEQ_CST);
}
static uint32_t hwcr_aload_u32_acq(const hwcr_atomic_u32_t *p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
static void hwcr_astore_u32_rel(hwcr_atomic_u32_t *p, uint32_t v) {
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
}
static void hwcr_astore_u32_rlx(hwcr_atomic_u32_t *p, uint32_t v) {
    __atomic_store_n(p, v, __ATOMIC_RELAXED);
}
static uint64_t hwcr_aload_u64_acq(const hwcr_atomic_u64_t *p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
}
static void hwcr_astore_u64_rel(hwcr_atomic_u64_t *p, uint64_t v) {
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
}
static void hwcr_astore_u64_rlx(hwcr_atomic_u64_t *p, uint64_t v) {
    __atomic_store_n(p, v, __ATOMIC_RELAXED);
}
static void hwcr_fence_rel(void) {
#if !defined(__SANITIZE_THREAD__)
    __atomic_thread_fence(__ATOMIC_RELEASE);
#endif
}
static void hwcr_fence_sc(void) {
#if !defined(__SANITIZE_THREAD__)
    __atomic_thread_fence(__ATOMIC_SEQ_CST);
#endif
}

#else /* Single-threaded ISO C99 fallback (volatile only) */

static uint32_t hwcr_aload_u32_sc(const hwcr_atomic_u32_t *p) {
    return *p;
}
static void hwcr_astore_u32_sc(hwcr_atomic_u32_t *p, uint32_t v) {
    *p = v;
}
static uint32_t hwcr_aload_u32_acq(const hwcr_atomic_u32_t *p) {
    return *p;
}
static void hwcr_astore_u32_rel(hwcr_atomic_u32_t *p, uint32_t v) {
    *p = v;
}
static void hwcr_astore_u32_rlx(hwcr_atomic_u32_t *p, uint32_t v) {
    *p = v;
}
static uint64_t hwcr_aload_u64_acq(const hwcr_atomic_u64_t *p) {
    return *p;
}
static void hwcr_astore_u64_rel(hwcr_atomic_u64_t *p, uint64_t v) {
    *p = v;
}
static void hwcr_astore_u64_rlx(hwcr_atomic_u64_t *p, uint64_t v) {
    *p = v;
}
static void hwcr_fence_rel(void) {
    /* No-op in single-threaded C99 mode. */
}
static void hwcr_fence_sc(void) {
    /* No-op in single-threaded C99 mode. */
}

#endif

/* =========================================================================
 * Little-endian wire encoding helpers (zero unaligned / aliasing UB)
 * ========================================================================= */
static uint16_t hwcr_get_le16(const uint8_t *p) {
    return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static void hwcr_put_le16(uint8_t *p, uint16_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
}

static uint32_t hwcr_get_le32(const uint8_t *p) {
    return ((uint32_t)p[0]) |
           ((uint32_t)p[1] << 8) |
           ((uint32_t)p[2] << 16) |
           ((uint32_t)p[3] << 24);
}

static void hwcr_put_le32(uint8_t *p, uint32_t v) {
    p[0] = (uint8_t)(v & 0xFFU);
    p[1] = (uint8_t)((v >> 8) & 0xFFU);
    p[2] = (uint8_t)((v >> 16) & 0xFFU);
    p[3] = (uint8_t)((v >> 24) & 0xFFU);
}

static uint64_t hwcr_get_le64(const uint8_t *p) {
    return ((uint64_t)hwcr_get_le32(p)) |
           ((uint64_t)hwcr_get_le32(p + 4) << 32);
}

static void hwcr_put_le64(uint8_t *p, uint64_t v) {
    hwcr_put_le32(p, (uint32_t)(v & 0xFFFFFFFFULL));
    hwcr_put_le32(p + 4, (uint32_t)(v >> 32));
}

static uint32_t hwcr_f32_to_bits(float x) {
    uint32_t u = 0U;
    memcpy(&u, &x, sizeof(u));
    return u;
}

static float hwcr_bits_to_f32(uint32_t u) {
    float x = 0.0f;
    memcpy(&x, &u, sizeof(x));
    return x;
}

static int hwcr_bits_f32_is_finite(uint32_t u) {
    return ((u & 0x7F800000U) != 0x7F800000U);
}

static int hwcr_u8_to_i8_val(uint8_t u) {
    return (u < 128U) ? (int)u : ((int)u - 256);
}

/* =========================================================================
 * Castagnoli CRC-32C table (reflected poly 0x82F63B78, RFC 3720 / iSCSI)
 * ========================================================================= */
static const uint32_t HWCR_CRC32C_TABLE[256] = {
    0x00000000U, 0xF26B8303U, 0xE13B70F7U, 0x1350F3F4U,
    0xC79A971FU, 0x35F1141CU, 0x26A1E7E8U, 0xD4CA64EBU,
    0x8AD958CFU, 0x78B2DBCCU, 0x6BE22838U, 0x9989AB3BU,
    0x4D43CFD0U, 0xBF284CD3U, 0xAC78BF27U, 0x5E133C24U,
    0x105EC76FU, 0xE235446CU, 0xF165B798U, 0x030E349BU,
    0xD7C45070U, 0x25AFD373U, 0x36FF2087U, 0xC494A384U,
    0x9A879FA0U, 0x68EC1CA3U, 0x7BBCEF57U, 0x89D76C54U,
    0x5D1D08BFU, 0xAF768BBCU, 0xBC267848U, 0x4E4DFB4BU,
    0x20BD8EDEU, 0xD2D60DDDU, 0xC186FE29U, 0x33ED7D2AU,
    0xE72719C1U, 0x154C9AC2U, 0x061C6936U, 0xF477EA35U,
    0xAA64D611U, 0x580F5512U, 0x4B5FA6E6U, 0xB93425E5U,
    0x6DFE410EU, 0x9F95C20DU, 0x8CC531F9U, 0x7EAEB2FAU,
    0x30E349B1U, 0xC288CAB2U, 0xD1D83946U, 0x23B3BA45U,
    0xF779DEAEU, 0x05125DADU, 0x1642AE59U, 0xE4292D5AU,
    0xBA3A117EU, 0x4851927DU, 0x5B016189U, 0xA96AE28AU,
    0x7DA08661U, 0x8FCB0562U, 0x9C9BF696U, 0x6EF07595U,
    0x417B1DBCU, 0xB3109EBFU, 0xA0406D4BU, 0x522BEE48U,
    0x86E18AA3U, 0x748A09A0U, 0x67DAFA54U, 0x95B17957U,
    0xCBA24573U, 0x39C9C670U, 0x2A993584U, 0xD8F2B687U,
    0x0C38D26CU, 0xFE53516FU, 0xED03A29BU, 0x1F682198U,
    0x5125DAD3U, 0xA34E59D0U, 0xB01EAA24U, 0x42752927U,
    0x96BF4DCCU, 0x64D4CECFU, 0x77843D3BU, 0x85EFBE38U,
    0xDBFC821CU, 0x2997011FU, 0x3AC7F2EBU, 0xC8AC71E8U,
    0x1C661503U, 0xEE0D9600U, 0xFD5D65F4U, 0x0F36E6F7U,
    0x61C69362U, 0x93AD1061U, 0x80FDE395U, 0x72966096U,
    0xA65C047DU, 0x5437877EU, 0x4767748AU, 0xB50CF789U,
    0xEB1FCBADU, 0x197448AEU, 0x0A24BB5AU, 0xF84F3859U,
    0x2C855CB2U, 0xDEEEDFB1U, 0xCDBE2C45U, 0x3FD5AF46U,
    0x7198540DU, 0x83F3D70EU, 0x90A324FAU, 0x62C8A7F9U,
    0xB602C312U, 0x44694011U, 0x5739B3E5U, 0xA55230E6U,
    0xFB410CC2U, 0x092A8FC1U, 0x1A7A7C35U, 0xE811FF36U,
    0x3CDB9BDDU, 0xCEB018DEU, 0xDDE0EB2AU, 0x2F8B6829U,
    0x82F63B78U, 0x709DB87BU, 0x63CD4B8FU, 0x91A6C88CU,
    0x456CAC67U, 0xB7072F64U, 0xA457DC90U, 0x563C5F93U,
    0x082F63B7U, 0xFA44E0B4U, 0xE9141340U, 0x1B7F9043U,
    0xCFB5F4A8U, 0x3DDE77ABU, 0x2E8E845FU, 0xDCE5075CU,
    0x92A8FC17U, 0x60C37F14U, 0x73938CE0U, 0x81F80FE3U,
    0x55326B08U, 0xA759E80BU, 0xB4091BFFU, 0x466298FCU,
    0x1871A4D8U, 0xEA1A27DBU, 0xF94AD42FU, 0x0B21572CU,
    0xDFEB33C7U, 0x2D80B0C4U, 0x3ED04330U, 0xCCBBC033U,
    0xA24BB5A6U, 0x502036A5U, 0x4370C551U, 0xB11B4652U,
    0x65D122B9U, 0x97BAA1BAU, 0x84EA524EU, 0x7681D14DU,
    0x2892ED69U, 0xDAF96E6AU, 0xC9A99D9EU, 0x3BC21E9DU,
    0xEF087A76U, 0x1D63F975U, 0x0E330A81U, 0xFC588982U,
    0xB21572C9U, 0x407EF1CAU, 0x532E023EU, 0xA145813DU,
    0x758FE5D6U, 0x87E466D5U, 0x94B49521U, 0x66DF1622U,
    0x38CC2A06U, 0xCAA7A905U, 0xD9F75AF1U, 0x2B9CD9F2U,
    0xFF56BD19U, 0x0D3D3E1AU, 0x1E6DCDEEU, 0xEC064EEDU,
    0xC38D26C4U, 0x31E6A5C7U, 0x22B65633U, 0xD0DDD530U,
    0x0417B1DBU, 0xF67C32D8U, 0xE52CC12CU, 0x1747422FU,
    0x49547E0BU, 0xBB3FFD08U, 0xA86F0EFCU, 0x5A048DFFU,
    0x8ECEE914U, 0x7CA56A17U, 0x6FF599E3U, 0x9D9E1AE0U,
    0xD3D3E1ABU, 0x21B862A8U, 0x32E8915CU, 0xC083125FU,
    0x144976B4U, 0xE622F5B7U, 0xF5720643U, 0x07198540U,
    0x590AB964U, 0xAB613A67U, 0xB831C993U, 0x4A5A4A90U,
    0x9E902E7BU, 0x6CFBAD78U, 0x7FAB5E8CU, 0x8DC0DD8FU,
    0xE330A81AU, 0x115B2B19U, 0x020BD8EDU, 0xF0605BEEU,
    0x24AA3F05U, 0xD6C1BC06U, 0xC5914FF2U, 0x37FACCF1U,
    0x69E9F0D5U, 0x9B8273D6U, 0x88D28022U, 0x7AB90321U,
    0xAE7367CAU, 0x5C18E4C9U, 0x4F48173DU, 0xBD23943EU,
    0xF36E6F75U, 0x0105EC76U, 0x12551F82U, 0xE03E9C81U,
    0x34F4F86AU, 0xC69F7B69U, 0xD5CF889DU, 0x27A40B9EU,
    0x79B737BAU, 0x8BDCB4B9U, 0x988C474DU, 0x6AE7C44EU,
    0xBE2DA0A5U, 0x4C4623A6U, 0x5F16D052U, 0xAD7D5351U
};

uint32_t hwcr_crc32c_update(uint32_t crc_init, const uint8_t *data, size_t len) {
    uint32_t crc = crc_init ^ 0xFFFFFFFFU;
    size_t i;
    if (data == NULL && len != 0U) {
        return crc_init;
    }
    for (i = 0U; i < len; ++i) {
        uint32_t idx = (crc ^ (uint32_t)data[i]) & 0xFFU;
        crc = (crc >> 8) ^ HWCR_CRC32C_TABLE[idx];
    }
    return crc ^ 0xFFFFFFFFU;
}

uint32_t hwcr_crc32c(const uint8_t *data, size_t len) {
    return hwcr_crc32c_update(0U, data, len);
}

/* =========================================================================
 * Status strings, alignment, sizing
 * ========================================================================= */
const char *hwcr_status_str(hwcr_status_t st) {
    switch (st) {
    case HWCR_OK:                return "HWCR_OK";
    case HWCR_ERR_INVALID_ARG:   return "HWCR_ERR_INVALID_ARG";
    case HWCR_ERR_MISALIGNED:    return "HWCR_ERR_MISALIGNED";
    case HWCR_ERR_BUF_TOO_SMALL: return "HWCR_ERR_BUF_TOO_SMALL";
    case HWCR_ERR_OVERFLOW:      return "HWCR_ERR_OVERFLOW";
    case HWCR_ERR_TRUNCATED:     return "HWCR_ERR_TRUNCATED";
    case HWCR_ERR_BAD_MAGIC:     return "HWCR_ERR_BAD_MAGIC";
    case HWCR_ERR_BAD_HEADER:    return "HWCR_ERR_BAD_HEADER";
    case HWCR_ERR_CRC_HEADER:    return "HWCR_ERR_CRC_HEADER";
    case HWCR_ERR_CRC_PAYLOAD:   return "HWCR_ERR_CRC_PAYLOAD";
    case HWCR_ERR_BAD_PADDING:   return "HWCR_ERR_BAD_PADDING";
    case HWCR_ERR_SEQ_MISMATCH:  return "HWCR_ERR_SEQ_MISMATCH";
    case HWCR_ERR_ABA_MISMATCH:  return "HWCR_ERR_ABA_MISMATCH";
    case HWCR_ERR_SLOT_MISMATCH: return "HWCR_ERR_SLOT_MISMATCH";
    case HWCR_ERR_NONFINITE:     return "HWCR_ERR_NONFINITE";
    case HWCR_ERR_RANGE:         return "HWCR_ERR_RANGE";
    case HWCR_ERR_TIMEOUT:       return "HWCR_ERR_TIMEOUT";
    case HWCR_ERR_ECHO_MISMATCH: return "HWCR_ERR_ECHO_MISMATCH";
    default:                     return "HWCR_ERR_UNKNOWN";
    }
}

const char *hwcr_atomic_mode(void) {
    return HWCR_ATOMIC_MODE_STR;
}

int hwcr_is_aligned_128(const void *ptr) {
    if (ptr == NULL) {
        return 0;
    }
#if defined(UINTPTR_MAX)
    return (((uintptr_t)ptr & (uintptr_t)(HWCR_ALIGN_BYTES - 1U)) == (uintptr_t)0U);
#else
    return (((size_t)ptr & (size_t)(HWCR_ALIGN_BYTES - 1U)) == (size_t)0U);
#endif
}

hwcr_status_t hwcr_round_up_128(size_t n, size_t *out) {
    size_t mask = (size_t)(HWCR_ALIGN_BYTES - 1U);
    if (out == NULL) {
        return HWCR_ERR_INVALID_ARG;
    }
    if (n > ((size_t)-1) - mask) {
        return HWCR_ERR_OVERFLOW;
    }
    *out = (n + mask) & ~mask;
    return HWCR_OK;
}

hwcr_status_t hwcr_channel_required_bytes(size_t slot_payload_cap, size_t *out_bytes) {
    size_t fixed = (size_t)HWCR_NUM_SLOTS * ((size_t)HWCR_CTRL_BYTES + (size_t)HWCR_HEADER_BYTES);
    if (out_bytes == NULL || slot_payload_cap == 0U) {
        return HWCR_ERR_INVALID_ARG;
    }
    if ((slot_payload_cap & (size_t)(HWCR_ALIGN_BYTES - 1U)) != 0U) {
        return HWCR_ERR_MISALIGNED;
    }
    if (slot_payload_cap > (((size_t)-1) - fixed) / (size_t)HWCR_NUM_SLOTS) {
        return HWCR_ERR_OVERFLOW;
    }
    *out_bytes = fixed + (size_t)HWCR_NUM_SLOTS * slot_payload_cap;
    return HWCR_OK;
}

/* =========================================================================
 * IEEE-754 binary16 <-> binary32 conversion (zero libm, zero UB)
 * ========================================================================= */
int hwcr_f32_is_finite(float x) {
    return hwcr_bits_f32_is_finite(hwcr_f32_to_bits(x));
}

int hwcr_f16_is_finite(uint16_t h) {
    return ((h & 0x7C00U) != 0x7C00U);
}

uint16_t hwcr_f32_to_f16(float x) {
    uint32_t u = hwcr_f32_to_bits(x);
    uint32_t sign = (u >> 31) & 1U;
    uint32_t exp = (u >> 23) & 0xFFU;
    uint32_t mant = u & 0x7FFFFFU;
    int32_t e;

    if (exp == 0xFFU) {
        if (mant != 0U) {
            return (uint16_t)((sign << 15) | 0x7E00U); /* quiet NaN */
        }
        return (uint16_t)((sign << 15) | 0x7C00U);     /* +/- Inf */
    }
    if (exp == 0U) {
        return (uint16_t)(sign << 15);                 /* zero / F32 subnormal */
    }

    e = (int32_t)exp - 127;
    if (e > 15) {
        return (uint16_t)((sign << 15) | 0x7C00U);     /* overflow to Inf */
    }
    if (e >= -14) {
        uint32_t half_mant = mant >> 13;
        uint32_t rem = mant & 0x1FFFU;
        if (rem > 0x1000U || (rem == 0x1000U && (half_mant & 1U) != 0U)) {
            half_mant += 1U;
            if (half_mant == 0x400U) {
                half_mant = 0U;
                e += 1;
                if (e > 15) {
                    return (uint16_t)((sign << 15) | 0x7C00U);
                }
            }
        }
        return (uint16_t)((sign << 15) | ((uint32_t)(e + 15) << 10) | half_mant);
    }
    if (e >= -25) {
        uint32_t sig = mant | 0x800000U;
        uint32_t sh = (uint32_t)(-1 - e); /* range [14..24] */
        uint32_t half_mant = sig >> sh;
        uint32_t mask = (1U << sh) - 1U;
        uint32_t rem = sig & mask;
        uint32_t mid = 1U << (sh - 1U);
        if (rem > mid || (rem == mid && (half_mant & 1U) != 0U)) {
            half_mant += 1U;
        }
        /* Carry to 0x0400 naturally encodes min normal 2^-14. */
        return (uint16_t)((sign << 15) | half_mant);
    }
    return (uint16_t)(sign << 15);
}

float hwcr_f16_to_f32(uint16_t h) {
    uint32_t sign = ((uint32_t)h >> 15) & 1U;
    uint32_t exp = ((uint32_t)h >> 10) & 0x1FU;
    uint32_t mant = (uint32_t)h & 0x3FFU;
    uint32_t u;

    if (exp == 0U) {
        if (mant == 0U) {
            u = sign << 31;
        } else {
            int32_t e = -14;
            while ((mant & 0x400U) == 0U) {
                mant <<= 1;
                e -= 1;
            }
            mant &= 0x3FFU;
            u = (sign << 31) | ((uint32_t)(e + 127) << 23) | (mant << 13);
        }
    } else if (exp == 0x1FU) {
        if (mant != 0U) {
            u = (sign << 31) | 0x7FC00000U | (mant << 13); /* preserve payload bits */
        } else {
            u = (sign << 31) | 0x7F800000U;
        }
    } else {
        uint32_t f32_exp = exp + (127U - 15U);
        u = (sign << 31) | (f32_exp << 23) | (mant << 13);
    }
    return hwcr_bits_to_f32(u);
}

/* Exact ties-to-even rounding into [-127, 127] for finite float inputs */
static int hwcr_round_even_sym_i8(float v) {
    float av;
    int32_t fl;
    float frac;
    if (v >= 127.0f) {
        return 127;
    }
    if (v <= -127.0f) {
        return -127;
    }
    av = (v < 0.0f) ? -v : v;
    fl = (int32_t)av;
    frac = av - (float)fl;
    if (frac > 0.5f || (frac == 0.5f && (fl & 1) != 0)) {
        fl += 1;
    }
    return (v < 0.0f) ? (int)(-fl) : (int)fl;
}

/* =========================================================================
 * ABA nonce derivation (splitmix64 mixer, guaranteed non-zero)
 * ========================================================================= */
static uint64_t hwcr_splitmix64(uint64_t x) {
    x += 0x9E3779B97F4A7C15ULL;
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
    return x ^ (x >> 31);
}

uint64_t hwcr_derive_aba_nonce(uint64_t session_epoch, uint64_t seq, uint32_t direction) {
    uint64_t epoch = (session_epoch == 0ULL) ? 1ULL : session_epoch;
    uint64_t mix = hwcr_splitmix64(epoch ^ 0xD1B54A32D192ED03ULL);
    mix = hwcr_splitmix64(mix ^ seq ^ ((uint64_t)direction << 63));
    return (mix == 0ULL) ? 0xA5A5A5A55A5A5A5AULL : mix;
}

/* =========================================================================
 * 128 B-aligned burst copy & zero-pad verification helpers
 * ========================================================================= */
static void hwcr_burst_write_128(uint8_t *dst_128,
                                 const uint8_t *src,
                                 size_t payload_bytes,
                                 size_t burst_bytes) {
    size_t offset = 0U;
    size_t full_bursts = payload_bytes / HWCR_ALIGN_BYTES;
    size_t b;
    /* In GPU/WC BAR integration, replace each 8 x 16 B burst with streaming
     * uint4 / _mm_stream_si128 stores followed by an sfence. */
    for (b = 0U; b < full_bursts; ++b) {
        size_t lane;
        for (lane = 0U; lane < HWCR_LANES_PER_BURST; ++lane) {
            memcpy(dst_128 + offset + lane * HWCR_LANE_BYTES,
                   src + offset + lane * HWCR_LANE_BYTES,
                   HWCR_LANE_BYTES);
        }
        offset += HWCR_ALIGN_BYTES;
    }
    if (offset < payload_bytes) {
        size_t rem = payload_bytes - offset;
        memcpy(dst_128 + offset, src + offset, rem);
    }
    if (payload_bytes < burst_bytes) {
        memset(dst_128 + payload_bytes, 0, burst_bytes - payload_bytes);
    }
}

static void hwcr_burst_read_128(uint8_t *dst,
                                const uint8_t *src_128,
                                size_t burst_bytes) {
    size_t offset = 0U;
    size_t full_bursts = burst_bytes / HWCR_ALIGN_BYTES;
    size_t b;
    for (b = 0U; b < full_bursts; ++b) {
        size_t lane;
        for (lane = 0U; lane < HWCR_LANES_PER_BURST; ++lane) {
            memcpy(dst + offset + lane * HWCR_LANE_BYTES,
                   src_128 + offset + lane * HWCR_LANE_BYTES,
                   HWCR_LANE_BYTES);
        }
        offset += HWCR_ALIGN_BYTES;
    }
}

static int hwcr_check_zero_range(const uint8_t *buf, size_t start, size_t end) {
    size_t i;
    for (i = start; i < end; ++i) {
        if (buf[i] != 0U) {
            return 0;
        }
    }
    return 1;
}

/* =========================================================================
 * Wire header encode / decode+verify
 * ========================================================================= */
hwcr_status_t hwcr_header_encode(uint8_t out_hdr[HWCR_HEADER_BYTES],
                                 const hwcr_frame_header_t *hdr) {
    uint32_t hcrc;
    if (out_hdr == NULL || hdr == NULL) {
        return HWCR_ERR_INVALID_ARG;
    }
    memset(out_hdr, 0, HWCR_HEADER_BYTES);
    hwcr_put_le32(out_hdr +  0, HWCR_FRAME_MAGIC);
    hwcr_put_le16(out_hdr +  4, HWCR_PROTO_VERSION);
    hwcr_put_le16(out_hdr +  6, HWCR_HEADER_BYTES);
    hwcr_put_le64(out_hdr +  8, hdr->seq);
    hwcr_put_le64(out_hdr + 16, hdr->aba_nonce);
    hwcr_put_le32(out_hdr + 24, hdr->slot_id);
    hwcr_put_le32(out_hdr + 28, hdr->direction);
    hwcr_put_le32(out_hdr + 32, hdr->codec);
    hwcr_put_le32(out_hdr + 36, hdr->flags);
    hwcr_put_le32(out_hdr + 40, hdr->m_tokens);
    hwcr_put_le32(out_hdr + 44, hdr->hidden_dim);
    hwcr_put_le32(out_hdr + 48, hdr->elem_count);
    hwcr_put_le32(out_hdr + 52, hdr->payload_bytes);
    hwcr_put_le32(out_hdr + 56, hdr->burst_bytes);
    hwcr_put_le32(out_hdr + 60, hdr->q8_block_count);
    hwcr_put_le64(out_hdr + 64, hdr->echo_seq);
    hwcr_put_le64(out_hdr + 72, hdr->echo_aba_nonce);
    hwcr_put_le32(out_hdr + 80, hdr->crc32c_payload);
    /* bytes 84..123 reserved zero */
    hcrc = hwcr_crc32c(out_hdr, 124U);
    hwcr_put_le32(out_hdr + 124, hcrc);
    return HWCR_OK;
}

hwcr_status_t hwcr_header_decode_verify(const uint8_t raw_hdr[HWCR_HEADER_BYTES],
                                        hwcr_frame_header_t *out_hdr) {
    hwcr_frame_header_t tmp;
    uint32_t expected_hcrc;
    uint32_t known_flags = HWCR_FLAG_ECHO_REQ | HWCR_FLAG_ECHO_ACK |
                           HWCR_FLAG_FALLBACK_RAW | HWCR_FLAG_NONFINITE_RAW;
    if (raw_hdr == NULL || out_hdr == NULL) {
        return HWCR_ERR_INVALID_ARG;
    }

    tmp.magic = hwcr_get_le32(raw_hdr + 0);
    if (tmp.magic != HWCR_FRAME_MAGIC) {
        return HWCR_ERR_BAD_MAGIC;
    }
    tmp.version = hwcr_get_le16(raw_hdr + 4);
    tmp.header_bytes = hwcr_get_le16(raw_hdr + 6);
    if (tmp.version != HWCR_PROTO_VERSION || tmp.header_bytes != HWCR_HEADER_BYTES) {
        return HWCR_ERR_BAD_HEADER;
    }
    if (!hwcr_check_zero_range(raw_hdr, 84U, 124U)) {
        return HWCR_ERR_BAD_HEADER;
    }
    tmp.crc32c_header = hwcr_get_le32(raw_hdr + 124);
    expected_hcrc = hwcr_crc32c(raw_hdr, 124U);
    if (tmp.crc32c_header != expected_hcrc) {
        return HWCR_ERR_CRC_HEADER;
    }

    tmp.seq            = hwcr_get_le64(raw_hdr + 8);
    tmp.aba_nonce      = hwcr_get_le64(raw_hdr + 16);
    tmp.slot_id        = hwcr_get_le32(raw_hdr + 24);
    tmp.direction      = hwcr_get_le32(raw_hdr + 28);
    tmp.codec          = hwcr_get_le32(raw_hdr + 32);
    tmp.flags          = hwcr_get_le32(raw_hdr + 36);
    tmp.m_tokens       = hwcr_get_le32(raw_hdr + 40);
    tmp.hidden_dim     = hwcr_get_le32(raw_hdr + 44);
    tmp.elem_count     = hwcr_get_le32(raw_hdr + 48);
    tmp.payload_bytes  = hwcr_get_le32(raw_hdr + 52);
    tmp.burst_bytes    = hwcr_get_le32(raw_hdr + 56);
    tmp.q8_block_count = hwcr_get_le32(raw_hdr + 60);
    tmp.echo_seq       = hwcr_get_le64(raw_hdr + 64);
    tmp.echo_aba_nonce = hwcr_get_le64(raw_hdr + 72);
    tmp.crc32c_payload = hwcr_get_le32(raw_hdr + 80);

    if (tmp.direction != HWCR_DIR_FWD && tmp.direction != HWCR_DIR_ECHO) {
        return HWCR_ERR_BAD_HEADER;
    }
    if (tmp.codec != HWCR_CODEC_FP32_RAW && tmp.codec != HWCR_CODEC_Q8_0) {
        return HWCR_ERR_BAD_HEADER;
    }
    if ((tmp.flags & ~known_flags) != 0U) {
        return HWCR_ERR_BAD_HEADER;
    }
    if (tmp.m_tokens == 0U || tmp.hidden_dim == 0U) {
        return HWCR_ERR_BAD_HEADER;
    }
    if (tmp.m_tokens > UINT32_MAX / tmp.hidden_dim) {
        return HWCR_ERR_OVERFLOW;
    }
    if (tmp.elem_count != tmp.m_tokens * tmp.hidden_dim) {
        return HWCR_ERR_BAD_HEADER;
    }
    if (tmp.seq == 0ULL) {
        return HWCR_ERR_SEQ_MISMATCH;
    }
    if (tmp.aba_nonce == 0ULL) {
        return HWCR_ERR_ABA_MISMATCH;
    }
    if (tmp.slot_id >= HWCR_NUM_SLOTS) {
        return HWCR_ERR_SLOT_MISMATCH;
    }
    *out_hdr = tmp;
    return HWCR_OK;
}

/* =========================================================================
 * Q8_0 prefill compression codec & FP32 raw path
 * ========================================================================= */
hwcr_status_t hwcr_payload_size_fp32(uint32_t elem_count, uint32_t *out_bytes) {
    if (out_bytes == NULL || elem_count == 0U) {
        return HWCR_ERR_INVALID_ARG;
    }
    if (elem_count > UINT32_MAX / 4U) {
        return HWCR_ERR_OVERFLOW;
    }
    *out_bytes = elem_count * 4U;
    return HWCR_OK;
}

hwcr_status_t hwcr_payload_size_q8_0(uint32_t elem_count,
                                     uint32_t *out_blocks,
                                     uint32_t *out_bytes) {
    uint32_t blocks;
    if (out_blocks == NULL || out_bytes == NULL || elem_count == 0U) {
        return HWCR_ERR_INVALID_ARG;
    }
    blocks = (elem_count - 1U) / HWCR_Q8_BLOCK_ELEMS + 1U;
    if (blocks > UINT32_MAX / HWCR_Q8_BLOCK_BYTES) {
        return HWCR_ERR_OVERFLOW;
    }
    *out_blocks = blocks;
    *out_bytes = blocks * HWCR_Q8_BLOCK_BYTES;
    return HWCR_OK;
}

hwcr_status_t hwcr_q8_0_encode(const float *src,
                               uint32_t elem_count,
                               uint8_t *dst,
                               size_t dst_cap,
                               uint32_t *out_blocks,
                               uint32_t *out_bytes) {
    uint32_t blocks = 0U;
    uint32_t need_bytes = 0U;
    uint32_t b;
    hwcr_status_t st;

    if (src == NULL || dst == NULL || elem_count == 0U) {
        return HWCR_ERR_INVALID_ARG;
    }
    st = hwcr_payload_size_q8_0(elem_count, &blocks, &need_bytes);
    if (st != HWCR_OK) {
        return st;
    }
    if (dst_cap < (size_t)need_bytes) {
        return HWCR_ERR_BUF_TOO_SMALL;
    }

    for (b = 0U; b < blocks; ++b) {
        uint32_t start = b * HWCR_Q8_BLOCK_ELEMS;
        uint32_t rem = elem_count - start;
        uint32_t count = (rem < HWCR_Q8_BLOCK_ELEMS) ? rem : HWCR_Q8_BLOCK_ELEMS;
        uint32_t j;
        float amax = 0.0f;
        uint8_t *blk = dst + (size_t)b * HWCR_Q8_BLOCK_BYTES;

        /* Validate finiteness and find block max|x| */
        for (j = 0U; j < count; ++j) {
            float x = src[start + j];
            float ax;
            if (!hwcr_f32_is_finite(x)) {
                return HWCR_ERR_NONFINITE;
            }
            ax = (x < 0.0f) ? -x : x;
            if (ax > amax) {
                amax = ax;
            }
        }

        if (amax == 0.0f) {
            hwcr_put_le16(blk, 0U);
            memset(blk + 2U, 0, HWCR_Q8_BLOCK_ELEMS);
        } else {
            float d_raw = amax / 127.0f;
            uint16_t d_f16 = hwcr_f32_to_f16(d_raw);
            float d_q;
            float inv_d;

            if (!hwcr_f16_is_finite(d_f16)) {
                return HWCR_ERR_RANGE;
            }
            d_q = hwcr_f16_to_f32(d_f16);
            if (!hwcr_f32_is_finite(d_q) || d_q == 0.0f) {
                return HWCR_ERR_RANGE;
            }
            /* Guard extreme rounding overshoot (normal case <= 127.06) */
            if (amax > d_q * 128.0f) {
                return HWCR_ERR_RANGE;
            }
            inv_d = 1.0f / d_q;
            if (!hwcr_f32_is_finite(inv_d)) {
                return HWCR_ERR_RANGE;
            }

            hwcr_put_le16(blk, d_f16);
            for (j = 0U; j < count; ++j) {
                int q = hwcr_round_even_sym_i8(src[start + j] * inv_d);
                blk[2U + j] = (uint8_t)(q & 0xFF);
            }
            for (; j < HWCR_Q8_BLOCK_ELEMS; ++j) {
                blk[2U + j] = 0U;
            }
        }
    }

    if (out_blocks != NULL) {
        *out_blocks = blocks;
    }
    if (out_bytes != NULL) {
        *out_bytes = need_bytes;
    }
    return HWCR_OK;
}

static hwcr_status_t hwcr_q8_0_validate_wire(const uint8_t *src,
                                             size_t src_bytes,
                                             uint32_t elem_count,
                                             uint32_t *out_blocks) {
    uint32_t blocks = 0U;
    uint32_t need_bytes = 0U;
    uint32_t b;
    hwcr_status_t st;

    if (src == NULL || elem_count == 0U) {
        return HWCR_ERR_INVALID_ARG;
    }
    st = hwcr_payload_size_q8_0(elem_count, &blocks, &need_bytes);
    if (st != HWCR_OK) {
        return st;
    }
    if (src_bytes != (size_t)need_bytes) {
        return HWCR_ERR_TRUNCATED;
    }
    for (b = 0U; b < blocks; ++b) {
        const uint8_t *blk = src + (size_t)b * HWCR_Q8_BLOCK_BYTES;
        uint16_t d_f16 = hwcr_get_le16(blk);
        float d_q;
        uint32_t start = b * HWCR_Q8_BLOCK_ELEMS;
        uint32_t rem = elem_count - start;
        uint32_t count = (rem < HWCR_Q8_BLOCK_ELEMS) ? rem : HWCR_Q8_BLOCK_ELEMS;

        if (!hwcr_f16_is_finite(d_f16)) {
            return HWCR_ERR_NONFINITE;
        }
        d_q = hwcr_f16_to_f32(d_f16);
        if (!hwcr_f32_is_finite(d_q)) {
            return HWCR_ERR_NONFINITE;
        }
        if (count < HWCR_Q8_BLOCK_ELEMS) {
            if (!hwcr_check_zero_range(blk + 2U, (size_t)count, HWCR_Q8_BLOCK_ELEMS)) {
                return HWCR_ERR_BAD_PADDING;
            }
        }
    }
    if (out_blocks != NULL) {
        *out_blocks = blocks;
    }
    return HWCR_OK;
}

hwcr_status_t hwcr_q8_0_decode(const uint8_t *src,
                               size_t src_bytes,
                               uint32_t elem_count,
                               float *dst,
                               size_t dst_cap_elems) {
    uint32_t blocks = 0U;
    uint32_t b;
    hwcr_status_t st;

    if (dst == NULL || dst_cap_elems < (size_t)elem_count) {
        return HWCR_ERR_BUF_TOO_SMALL;
    }
    /* Validate entire wire payload BEFORE writing a single output element. */
    st = hwcr_q8_0_validate_wire(src, src_bytes, elem_count, &blocks);
    if (st != HWCR_OK) {
        return st;
    }
    for (b = 0U; b < blocks; ++b) {
        const uint8_t *blk = src + (size_t)b * HWCR_Q8_BLOCK_BYTES;
        uint16_t d_f16 = hwcr_get_le16(blk);
        float d_q = hwcr_f16_to_f32(d_f16);
        uint32_t start = b * HWCR_Q8_BLOCK_ELEMS;
        uint32_t rem = elem_count - start;
        uint32_t count = (rem < HWCR_Q8_BLOCK_ELEMS) ? rem : HWCR_Q8_BLOCK_ELEMS;
        uint32_t j;
        for (j = 0U; j < count; ++j) {
            /* Handles -128..127 cleanly with zero negation UB. */
            int q = hwcr_u8_to_i8_val(blk[2U + j]);
            dst[start + j] = (float)q * d_q;
        }
    }
    return HWCR_OK;
}

hwcr_status_t hwcr_codec_pack(const float *src,
                              uint32_t m_tokens,
                              uint32_t hidden_dim,
                              int enable_q8_0,
                              int allow_nonfinite_fallback,
                              uint8_t *dst_burst,
                              size_t dst_burst_cap,
                              hwcr_codec_meta_t *out_meta) {
    uint32_t elem_count;
    uint32_t raw_bytes = 0U;
    uint32_t q8_blocks = 0U;
    uint32_t q8_bytes = 0U;
    uint32_t used_codec = HWCR_CODEC_FP32_RAW;
    uint32_t used_flags = HWCR_FLAG_NONE;
    uint32_t payload_bytes = 0U;
    size_t burst_bytes = 0U;
    hwcr_status_t st;
    uint32_t i;

    if (src == NULL || dst_burst == NULL || out_meta == NULL) {
        return HWCR_ERR_INVALID_ARG;
    }
    if (m_tokens == 0U || hidden_dim == 0U) {
        return HWCR_ERR_INVALID_ARG;
    }
    if (m_tokens > UINT32_MAX / hidden_dim) {
        return HWCR_ERR_OVERFLOW;
    }
    elem_count = m_tokens * hidden_dim;
    st = hwcr_payload_size_fp32(elem_count, &raw_bytes);
    if (st != HWCR_OK) {
        return st;
    }

    if (enable_q8_0 != 0 && m_tokens >= HWCR_Q8_MIN_M) {
        st = hwcr_payload_size_q8_0(elem_count, &q8_blocks, &q8_bytes);
        if (st == HWCR_OK) {
            size_t q8_burst = 0U;
            if (hwcr_round_up_128((size_t)q8_bytes, &q8_burst) == HWCR_OK &&
                q8_burst <= dst_burst_cap) {
                hwcr_status_t qst = hwcr_q8_0_encode(src, elem_count, dst_burst,
                                                     dst_burst_cap, &q8_blocks, &q8_bytes);
                if (qst == HWCR_OK) {
                    used_codec = HWCR_CODEC_Q8_0;
                    payload_bytes = q8_bytes;
                    burst_bytes = q8_burst;
                } else if (qst == HWCR_ERR_RANGE) {
                    /* Safe fallback to exact FP32 raw for extreme finite values */
                    used_codec = HWCR_CODEC_FP32_RAW;
                    used_flags |= HWCR_FLAG_FALLBACK_RAW;
                    q8_blocks = 0U;
                } else if (qst == HWCR_ERR_NONFINITE) {
                    if (allow_nonfinite_fallback == 0) {
                        return HWCR_ERR_NONFINITE;
                    }
                    used_codec = HWCR_CODEC_FP32_RAW;
                    used_flags |= HWCR_FLAG_FALLBACK_RAW | HWCR_FLAG_NONFINITE_RAW;
                    q8_blocks = 0U;
                } else {
                    return qst;
                }
            } else {
                /* Destination too small for Q8_0 burst */
                return HWCR_ERR_BUF_TOO_SMALL;
            }
        }
    }

    if (used_codec == HWCR_CODEC_FP32_RAW) {
        int saw_nonfinite = 0;
        st = hwcr_round_up_128((size_t)raw_bytes, &burst_bytes);
        if (st != HWCR_OK) {
            return st;
        }
        if (burst_bytes > dst_burst_cap) {
            return HWCR_ERR_BUF_TOO_SMALL;
        }
        /* Validate finiteness before writing (strict mode) */
        for (i = 0U; i < elem_count; ++i) {
            if (!hwcr_f32_is_finite(src[i])) {
                saw_nonfinite = 1;
                if (allow_nonfinite_fallback == 0) {
                    return HWCR_ERR_NONFINITE;
                }
            }
        }
        if (saw_nonfinite != 0) {
            used_flags |= HWCR_FLAG_NONFINITE_RAW;
        }
        for (i = 0U; i < elem_count; ++i) {
            hwcr_put_le32(dst_burst + (size_t)i * 4U, hwcr_f32_to_bits(src[i]));
        }
        payload_bytes = raw_bytes;
        q8_blocks = 0U;
    }

    if (payload_bytes < burst_bytes) {
        memset(dst_burst + payload_bytes, 0, burst_bytes - payload_bytes);
    }

    out_meta->codec = used_codec;
    out_meta->flags = used_flags;
    out_meta->m_tokens = m_tokens;
    out_meta->hidden_dim = hidden_dim;
    out_meta->elem_count = elem_count;
    out_meta->payload_bytes = payload_bytes;
    out_meta->burst_bytes = (uint32_t)burst_bytes;
    out_meta->q8_block_count = q8_blocks;
    return HWCR_OK;
}

hwcr_status_t hwcr_codec_unpack(const uint8_t *src_burst,
                                size_t src_burst_cap,
                                const hwcr_codec_meta_t *meta,
                                int allow_nonfinite,
                                float *dst_elems,
                                size_t dst_cap_elems) {
    size_t expected_burst = 0U;
    uint32_t i;
    hwcr_status_t st;

    if (src_burst == NULL || meta == NULL || dst_elems == NULL) {
        return HWCR_ERR_INVALID_ARG;
    }
    if (meta->m_tokens == 0U || meta->hidden_dim == 0U) {
        return HWCR_ERR_BAD_HEADER;
    }
    if (meta->m_tokens > UINT32_MAX / meta->hidden_dim ||
        meta->elem_count != meta->m_tokens * meta->hidden_dim) {
        return HWCR_ERR_BAD_HEADER;
    }
    if (dst_cap_elems < (size_t)meta->elem_count) {
        return HWCR_ERR_BUF_TOO_SMALL;
    }
    st = hwcr_round_up_128((size_t)meta->payload_bytes, &expected_burst);
    if (st != HWCR_OK) {
        return st;
    }
    if (meta->burst_bytes != expected_burst ||
        (meta->burst_bytes & (HWCR_ALIGN_BYTES - 1U)) != 0U ||
        (size_t)meta->burst_bytes > src_burst_cap) {
        return HWCR_ERR_TRUNCATED;
    }
    if (!hwcr_check_zero_range(src_burst, (size_t)meta->payload_bytes, (size_t)meta->burst_bytes)) {
        return HWCR_ERR_BAD_PADDING;
    }

    if (meta->codec == HWCR_CODEC_FP32_RAW) {
        uint32_t need_bytes = 0U;
        st = hwcr_payload_size_fp32(meta->elem_count, &need_bytes);
        if (st != HWCR_OK) {
            return st;
        }
        if (meta->q8_block_count != 0U) {
            return HWCR_ERR_BAD_HEADER;
        }
        if (meta->payload_bytes != need_bytes) {
            return HWCR_ERR_TRUNCATED;
        }
        if (allow_nonfinite == 0) {
            if ((meta->flags & HWCR_FLAG_NONFINITE_RAW) != 0U) {
                return HWCR_ERR_NONFINITE;
            }
            for (i = 0U; i < meta->elem_count; ++i) {
                uint32_t u = hwcr_get_le32(src_burst + (size_t)i * 4U);
                if (!hwcr_bits_f32_is_finite(u)) {
                    return HWCR_ERR_NONFINITE;
                }
            }
        }
        for (i = 0U; i < meta->elem_count; ++i) {
            dst_elems[i] = hwcr_bits_to_f32(hwcr_get_le32(src_burst + (size_t)i * 4U));
        }
        return HWCR_OK;
    }

    if (meta->codec == HWCR_CODEC_Q8_0) {
        uint32_t need_blocks = 0U;
        uint32_t need_bytes = 0U;
        st = hwcr_payload_size_q8_0(meta->elem_count, &need_blocks, &need_bytes);
        if (st != HWCR_OK) {
            return st;
        }
        if (meta->q8_block_count != need_blocks || meta->payload_bytes != need_bytes) {
            return HWCR_ERR_TRUNCATED;
        }
        if ((meta->flags & HWCR_FLAG_NONFINITE_RAW) != 0U) {
            return HWCR_ERR_NONFINITE;
        }
        return hwcr_q8_0_decode(src_burst, (size_t)meta->payload_bytes,
                                meta->elem_count, dst_elems, dst_cap_elems);
    }

    return HWCR_ERR_BAD_HEADER;
}

/* =========================================================================
 * Config, timeout guard, and 3-phase Dekker spin primitives
 * ========================================================================= */
void hwcr_config_default(hwcr_config_t *cfg) {
    if (cfg == NULL) {
        return;
    }
    memset(cfg, 0, sizeof(*cfg));
    cfg->timeout_ns = HWCR_DEFAULT_TIMEOUT_NS;
    cfg->session_epoch = 1ULL;
    cfg->enable_q8_0 = 1U;
}

static hwcr_status_t hwcr_validate_config(const hwcr_config_t *cfg, hwcr_config_t *out) {
    hwcr_config_t norm;
    if (cfg == NULL || out == NULL) {
        return HWCR_ERR_INVALID_ARG;
    }
    norm = *cfg;
    if (norm.timeout_ns == 0ULL) {
        norm.timeout_ns = HWCR_DEFAULT_TIMEOUT_NS;
    }
    if ((norm.cfg_flags & HWCR_CFG_ALLOW_EXTENDED_TIMEOUT) == 0U &&
        norm.timeout_ns > HWCR_WDDM_CAP_TIMEOUT_NS) {
        return HWCR_ERR_INVALID_ARG;
    }
    if (norm.now_ns == NULL && norm.max_spins == 0ULL) {
        return HWCR_ERR_INVALID_ARG;
    }
    if (norm.session_epoch == 0ULL) {
        norm.session_epoch = 1ULL;
    }
    *out = norm;
    return HWCR_OK;
}

typedef struct hwcr_wait_state {
    uint64_t start_ns;
    uint64_t spin_iter;
    int      has_clock;
} hwcr_wait_state_t;

static void hwcr_wait_init(hwcr_wait_state_t *ws, const hwcr_config_t *cfg) {
    ws->has_clock = (cfg->now_ns != NULL) ? 1 : 0;
    ws->start_ns = ws->has_clock ? cfg->now_ns(cfg->clock_ctx) : 0ULL;
    ws->spin_iter = 0ULL;
}

static hwcr_status_t hwcr_wait_step(hwcr_wait_state_t *ws, const hwcr_config_t *cfg) {
    ws->spin_iter += 1ULL;
    if (cfg->spin_hook != NULL) {
        cfg->spin_hook(ws->spin_iter, cfg->spin_ctx);
    }
    if (cfg->max_spins != 0ULL && ws->spin_iter >= cfg->max_spins) {
        return HWCR_ERR_TIMEOUT;
    }
    if (ws->has_clock) {
        uint64_t now = cfg->now_ns(cfg->clock_ctx);
        /* Fail closed if monotonic clock jumps backwards */
        if (now < ws->start_ns || (now - ws->start_ns) >= cfg->timeout_ns) {
            return HWCR_ERR_TIMEOUT;
        }
    }
    return HWCR_OK;
}

/* Phase 1 (Producer): acquire Dekker mutex and transition IDLE -> WRITING.
 * Returns HWCR_OK holding exclusive WRITING ownership, or HWCR_ERR_TIMEOUT
 * with prod_want rolled back to 0 cleanly (no stranded lock). */
static hwcr_status_t hwcr_claim_produce(hwcr_slot_ctrl_t *ctrl, const hwcr_config_t *cfg) {
    hwcr_wait_state_t ws;
    hwcr_wait_init(&ws, cfg);

    for (;;) {
        hwcr_astore_u32_sc(&ctrl->prod_want, 1U);
        hwcr_fence_sc();
        while (hwcr_aload_u32_sc(&ctrl->cons_want) != 0U) {
            if (hwcr_aload_u32_sc(&ctrl->turn) != 0U) {
                hwcr_astore_u32_sc(&ctrl->prod_want, 0U);
                while (hwcr_aload_u32_sc(&ctrl->turn) != 0U) {
                    if (hwcr_wait_step(&ws, cfg) != HWCR_OK) {
                        return HWCR_ERR_TIMEOUT;
                    }
                }
                hwcr_astore_u32_sc(&ctrl->prod_want, 1U);
                hwcr_fence_sc();
            } else {
                if (hwcr_wait_step(&ws, cfg) != HWCR_OK) {
                    hwcr_astore_u32_sc(&ctrl->prod_want, 0U);
                    return HWCR_ERR_TIMEOUT;
                }
            }
        }
        /* Dekker mutex held */
        if (hwcr_aload_u32_acq(&ctrl->phase) == HWCR_PHASE_IDLE) {
            hwcr_astore_u32_rel(&ctrl->phase, HWCR_PHASE_WRITING);
            hwcr_astore_u32_sc(&ctrl->turn, 1U);
            hwcr_astore_u32_sc(&ctrl->prod_want, 0U);
            return HWCR_OK;
        }
        /* Not IDLE yet: release Dekker mutex and retry until timeout */
        hwcr_astore_u32_sc(&ctrl->turn, 1U);
        hwcr_astore_u32_sc(&ctrl->prod_want, 0U);
        if (hwcr_wait_step(&ws, cfg) != HWCR_OK) {
            return HWCR_ERR_TIMEOUT;
        }
    }
}

/* Phase 3 entry (Consumer): acquire Dekker mutex and transition READY -> CONSUMING. */
static hwcr_status_t hwcr_claim_consume(hwcr_slot_ctrl_t *ctrl, const hwcr_config_t *cfg) {
    hwcr_wait_state_t ws;
    hwcr_wait_init(&ws, cfg);

    for (;;) {
        hwcr_astore_u32_sc(&ctrl->cons_want, 1U);
        hwcr_fence_sc();
        while (hwcr_aload_u32_sc(&ctrl->prod_want) != 0U) {
            if (hwcr_aload_u32_sc(&ctrl->turn) != 1U) {
                hwcr_astore_u32_sc(&ctrl->cons_want, 0U);
                while (hwcr_aload_u32_sc(&ctrl->turn) != 1U) {
                    if (hwcr_wait_step(&ws, cfg) != HWCR_OK) {
                        return HWCR_ERR_TIMEOUT;
                    }
                }
                hwcr_astore_u32_sc(&ctrl->cons_want, 1U);
                hwcr_fence_sc();
            } else {
                if (hwcr_wait_step(&ws, cfg) != HWCR_OK) {
                    hwcr_astore_u32_sc(&ctrl->cons_want, 0U);
                    return HWCR_ERR_TIMEOUT;
                }
            }
        }
        /* Dekker mutex held */
        if (hwcr_aload_u32_acq(&ctrl->phase) == HWCR_PHASE_READY) {
            hwcr_astore_u32_rel(&ctrl->phase, HWCR_PHASE_CONSUMING);
            hwcr_astore_u32_sc(&ctrl->turn, 0U);
            hwcr_astore_u32_sc(&ctrl->cons_want, 0U);
            return HWCR_OK;
        }
        /* Not READY yet: release Dekker mutex and retry until timeout */
        hwcr_astore_u32_sc(&ctrl->turn, 0U);
        hwcr_astore_u32_sc(&ctrl->cons_want, 0U);
        if (hwcr_wait_step(&ws, cfg) != HWCR_OK) {
            return HWCR_ERR_TIMEOUT;
        }
    }
}

static void hwcr_release_consume(hwcr_slot_ctrl_t *ctrl,
                                 uint64_t ack_seq,
                                 uint64_t ack_aba,
                                 hwcr_status_t st) {
    hwcr_astore_u64_rlx(&ctrl->ack_seq, ack_seq);
    hwcr_astore_u64_rlx(&ctrl->ack_aba, ack_aba);
    hwcr_astore_u32_rlx(&ctrl->ack_status, (uint32_t)(int32_t)st);
    hwcr_fence_rel();
    hwcr_astore_u32_rel(&ctrl->phase, HWCR_PHASE_IDLE);
}

/* =========================================================================
 * Channel init / attach
 * ========================================================================= */
static hwcr_status_t hwcr_setup_channel_ptrs(hwcr_channel_t *ch,
                                             uint8_t *aligned_mem,
                                             size_t mem_bytes,
                                             size_t slot_payload_cap,
                                             uint32_t direction,
                                             const hwcr_config_t *cfg) {
    size_t req_bytes = 0U;
    hwcr_config_t norm_cfg;
    hwcr_status_t st;
    size_t off;

    if (ch == NULL || aligned_mem == NULL) {
        return HWCR_ERR_INVALID_ARG;
    }
    if (direction != HWCR_DIR_FWD && direction != HWCR_DIR_ECHO) {
        return HWCR_ERR_INVALID_ARG;
    }
    if (!hwcr_is_aligned_128(aligned_mem)) {
        return HWCR_ERR_MISALIGNED;
    }
    st = hwcr_channel_required_bytes(slot_payload_cap, &req_bytes);
    if (st != HWCR_OK) {
        return st;
    }
    if (mem_bytes < req_bytes) {
        return HWCR_ERR_BUF_TOO_SMALL;
    }
    st = hwcr_validate_config(cfg, &norm_cfg);
    if (st != HWCR_OK) {
        return st;
    }

    memset(ch, 0, sizeof(*ch));
    ch->base = aligned_mem;
    ch->total_bytes = req_bytes;
    ch->slot_payload_cap = slot_payload_cap;
    ch->direction = direction;
    ch->next_prod_seq = 1ULL;
    ch->next_cons_seq = 1ULL;
    ch->cfg = norm_cfg;

    off = 0U;
    ch->ctrl[0] = (hwcr_slot_ctrl_t *)(void *)(aligned_mem + off);
    off += HWCR_CTRL_BYTES;
    ch->ctrl[1] = (hwcr_slot_ctrl_t *)(void *)(aligned_mem + off);
    off += HWCR_CTRL_BYTES;
    ch->hdr[0] = aligned_mem + off;
    off += HWCR_HEADER_BYTES;
    ch->payload[0] = aligned_mem + off;
    off += slot_payload_cap;
    ch->hdr[1] = aligned_mem + off;
    off += HWCR_HEADER_BYTES;
    ch->payload[1] = aligned_mem + off;

    return HWCR_OK;
}

hwcr_status_t hwcr_channel_init(hwcr_channel_t *ch,
                                uint8_t *aligned_mem,
                                size_t mem_bytes,
                                size_t slot_payload_cap,
                                uint32_t direction,
                                const hwcr_config_t *cfg) {
    uint32_t s;
    hwcr_status_t st = hwcr_setup_channel_ptrs(ch, aligned_mem, mem_bytes,
                                               slot_payload_cap, direction, cfg);
    if (st != HWCR_OK) {
        return st;
    }
    for (s = 0U; s < HWCR_NUM_SLOTS; ++s) {
        hwcr_astore_u32_rlx(&ch->ctrl[s]->phase, HWCR_PHASE_IDLE);
        hwcr_astore_u32_rlx(&ch->ctrl[s]->prod_want, 0U);
        hwcr_astore_u32_rlx(&ch->ctrl[s]->cons_want, 0U);
        hwcr_astore_u32_rlx(&ch->ctrl[s]->turn, 0U);
        hwcr_astore_u64_rlx(&ch->ctrl[s]->slot_seq, 0ULL);
        hwcr_astore_u64_rlx(&ch->ctrl[s]->slot_aba, 0ULL);
        hwcr_astore_u64_rlx(&ch->ctrl[s]->ack_seq, 0ULL);
        hwcr_astore_u64_rlx(&ch->ctrl[s]->ack_aba, 0ULL);
        hwcr_astore_u32_rlx(&ch->ctrl[s]->ack_status, 0U);
        hwcr_astore_u32_rlx(&ch->ctrl[s]->reserved0, 0U);
        memset(ch->ctrl[s]->pad, 0, sizeof(ch->ctrl[s]->pad));
        memset(ch->hdr[s], 0, HWCR_HEADER_BYTES);
    }
    hwcr_fence_sc();
    return HWCR_OK;
}

hwcr_status_t hwcr_channel_attach(hwcr_channel_t *ch,
                                  uint8_t *aligned_mem,
                                  size_t mem_bytes,
                                  size_t slot_payload_cap,
                                  uint32_t direction,
                                  const hwcr_config_t *cfg) {
    return hwcr_setup_channel_ptrs(ch, aligned_mem, mem_bytes,
                                   slot_payload_cap, direction, cfg);
}

/* =========================================================================
 * Low-level slot validate + decode (fail-closed; leaves dst_elems untouched)
 * ========================================================================= */
static hwcr_status_t hwcr_slot_validate_and_decode_copy(const uint8_t hdr_copy[HWCR_HEADER_BYTES],
                                                        const uint8_t *slot_payload,
                                                        size_t slot_payload_cap,
                                                        uint32_t expected_slot_id,
                                                        uint32_t expected_direction,
                                                        uint64_t expected_seq,
                                                        uint64_t expected_aba_nonce,
                                                        int check_echo,
                                                        uint64_t expected_echo_seq,
                                                        uint64_t expected_echo_aba,
                                                        float *dst_elems,
                                                        size_t dst_cap_elems,
                                                        hwcr_frame_header_t *out_hdr) {
    hwcr_frame_header_t hdr;
    hwcr_codec_meta_t meta;
    uint32_t calc_pcrc;
    hwcr_status_t st;

    if (slot_payload == NULL || dst_elems == NULL) {
        return HWCR_ERR_INVALID_ARG;
    }
    if (!hwcr_is_aligned_128(slot_payload)) {
        return HWCR_ERR_MISALIGNED;
    }
    if ((slot_payload_cap & (size_t)(HWCR_ALIGN_BYTES - 1U)) != 0U) {
        return HWCR_ERR_MISALIGNED;
    }

    st = hwcr_header_decode_verify(hdr_copy, &hdr);
    if (st != HWCR_OK) {
        return st;
    }
    if (hdr.slot_id != expected_slot_id ||
        hdr.slot_id != (uint32_t)((hdr.seq - 1ULL) & 1ULL)) {
        return HWCR_ERR_SLOT_MISMATCH;
    }
    if (hdr.direction != expected_direction) {
        return HWCR_ERR_BAD_HEADER;
    }
    if (expected_seq != 0ULL && hdr.seq != expected_seq) {
        return HWCR_ERR_SEQ_MISMATCH;
    }
    if (expected_aba_nonce != 0ULL && hdr.aba_nonce != expected_aba_nonce) {
        return HWCR_ERR_ABA_MISMATCH;
    }
    if (check_echo != 0) {
        if ((hdr.flags & HWCR_FLAG_ECHO_ACK) == 0U ||
            hdr.echo_seq != expected_echo_seq ||
            hdr.echo_aba_nonce != expected_echo_aba) {
            return HWCR_ERR_ECHO_MISMATCH;
        }
    }
    if (hdr.payload_bytes > hdr.burst_bytes ||
        (hdr.burst_bytes & (HWCR_ALIGN_BYTES - 1U)) != 0U ||
        (size_t)hdr.burst_bytes > slot_payload_cap) {
        return HWCR_ERR_TRUNCATED;
    }
    if (!hwcr_check_zero_range(slot_payload, (size_t)hdr.payload_bytes, (size_t)hdr.burst_bytes)) {
        return HWCR_ERR_BAD_PADDING;
    }

    calc_pcrc = hwcr_crc32c(slot_payload, (size_t)hdr.payload_bytes);
    if (calc_pcrc != hdr.crc32c_payload) {
        return HWCR_ERR_CRC_PAYLOAD;
    }

    meta.codec = hdr.codec;
    meta.flags = hdr.flags;
    meta.m_tokens = hdr.m_tokens;
    meta.hidden_dim = hdr.hidden_dim;
    meta.elem_count = hdr.elem_count;
    meta.payload_bytes = hdr.payload_bytes;
    meta.burst_bytes = hdr.burst_bytes;
    meta.q8_block_count = hdr.q8_block_count;

    st = hwcr_codec_unpack(slot_payload, slot_payload_cap, &meta,
                           0 /* strict finite */, dst_elems, dst_cap_elems);
    if (st != HWCR_OK) {
        return st;
    }
    if (out_hdr != NULL) {
        *out_hdr = hdr;
    }
    return HWCR_OK;
}

hwcr_status_t hwcr_slot_validate_and_decode(const uint8_t *slot_hdr_128,
                                            const uint8_t *slot_payload,
                                            size_t slot_payload_cap,
                                            uint32_t expected_slot_id,
                                            uint32_t expected_direction,
                                            uint64_t expected_seq,
                                            uint64_t expected_aba_nonce,
                                            int check_echo,
                                            uint64_t expected_echo_seq,
                                            uint64_t expected_echo_aba,
                                            float *dst_elems,
                                            size_t dst_cap_elems,
                                            hwcr_frame_header_t *out_hdr) {
    uint8_t hdr_copy[HWCR_HEADER_BYTES];

    if (slot_hdr_128 == NULL || slot_payload == NULL || dst_elems == NULL) {
        return HWCR_ERR_INVALID_ARG;
    }
    if (!hwcr_is_aligned_128(slot_hdr_128) || !hwcr_is_aligned_128(slot_payload)) {
        return HWCR_ERR_MISALIGNED;
    }
    memcpy(hdr_copy, slot_hdr_128, HWCR_HEADER_BYTES);
    return hwcr_slot_validate_and_decode_copy(hdr_copy,
                                              slot_payload,
                                              slot_payload_cap,
                                              expected_slot_id,
                                              expected_direction,
                                              expected_seq,
                                              expected_aba_nonce,
                                              check_echo,
                                              expected_echo_seq,
                                              expected_echo_aba,
                                              dst_elems,
                                              dst_cap_elems,
                                              out_hdr);
}

/* =========================================================================
 * Channel send / recv (3-phase Dekker / acquire-release)
 * ========================================================================= */
static hwcr_status_t hwcr_publish_wire_frame(hwcr_channel_t *ch,
                                             uint32_t slot_id,
                                             uint64_t seq,
                                             uint64_t aba,
                                             const uint8_t *wire_payload,
                                             const hwcr_frame_header_t *hdr_in,
                                             hwcr_frame_header_t *out_hdr) {
    uint8_t hdr_wire[HWCR_HEADER_BYTES];
    hwcr_frame_header_t hdr = *hdr_in;
    hwcr_status_t st;

    hdr.magic = HWCR_FRAME_MAGIC;
    hdr.version = HWCR_PROTO_VERSION;
    hdr.header_bytes = HWCR_HEADER_BYTES;
    hdr.seq = seq;
    hdr.aba_nonce = aba;
    hdr.slot_id = slot_id;
    hdr.direction = ch->direction;
    hdr.crc32c_payload = hwcr_crc32c(wire_payload, (size_t)hdr.payload_bytes);

    st = hwcr_header_encode(hdr_wire, &hdr);
    if (st != HWCR_OK) {
        return st;
    }
    hdr.crc32c_header = hwcr_get_le32(hdr_wire + 124);

    /* Phase 2: WC 128 B-aligned burst writes while holding WRITING phase. */
    hwcr_burst_write_128(ch->payload[slot_id], wire_payload,
                         (size_t)hdr.payload_bytes, (size_t)hdr.burst_bytes);
    hwcr_burst_write_128(ch->hdr[slot_id], hdr_wire,
                         HWCR_HEADER_BYTES, HWCR_HEADER_BYTES);

    /* Commit control-plane identity then release-publish READY. */
    hwcr_astore_u64_rel(&ch->ctrl[slot_id]->slot_seq, seq);
    hwcr_astore_u64_rel(&ch->ctrl[slot_id]->slot_aba, aba);
    hwcr_fence_rel();
    hwcr_astore_u32_rel(&ch->ctrl[slot_id]->phase, HWCR_PHASE_READY);

    ch->next_prod_seq = seq + 1ULL;
    ch->last_sent_seq = seq;
    ch->last_sent_aba = aba;
    if (out_hdr != NULL) {
        *out_hdr = hdr;
    }
    return HWCR_OK;
}

hwcr_status_t hwcr_channel_send(hwcr_channel_t *ch,
                                const float *src_elems,
                                uint32_t m_tokens,
                                uint32_t hidden_dim,
                                uint32_t frame_flags,
                                uint64_t echo_seq,
                                uint64_t echo_aba_nonce,
                                hwcr_frame_header_t *out_hdr) {
    uint64_t seq;
    uint64_t aba;
    uint32_t slot_id;
    hwcr_codec_meta_t meta;
    hwcr_frame_header_t hdr;
    uint8_t hdr_wire[HWCR_HEADER_BYTES];
    uint32_t known_flags = HWCR_FLAG_ECHO_REQ | HWCR_FLAG_ECHO_ACK;
    hwcr_status_t st;

    if (ch == NULL || src_elems == NULL) {
        return HWCR_ERR_INVALID_ARG;
    }
    if ((frame_flags & ~known_flags) != 0U) {
        return HWCR_ERR_INVALID_ARG;
    }
    if (m_tokens == 0U || hidden_dim == 0U) {
        return HWCR_ERR_INVALID_ARG;
    }
    if (m_tokens > UINT32_MAX / hidden_dim) {
        return HWCR_ERR_OVERFLOW;
    }
    if (ch->next_prod_seq == 0ULL || ch->next_prod_seq == UINT64_MAX) {
        return HWCR_ERR_OVERFLOW;
    }

    /* Quick upper-bound check before acquiring slot (exact check done in pack) */
    {
        uint32_t elem_count = m_tokens * hidden_dim;
        size_t need_cap = 0U;
        if (ch->cfg.enable_q8_0 != 0U && m_tokens >= HWCR_Q8_MIN_M) {
            uint32_t qb = 0U, qbytes = 0U;
            st = hwcr_payload_size_q8_0(elem_count, &qb, &qbytes);
            if (st != HWCR_OK) {
                return st;
            }
            st = hwcr_round_up_128((size_t)qbytes, &need_cap);
            if (st != HWCR_OK) {
                return st;
            }
        } else {
            uint32_t rbytes = 0U;
            st = hwcr_payload_size_fp32(elem_count, &rbytes);
            if (st != HWCR_OK) {
                return st;
            }
            st = hwcr_round_up_128((size_t)rbytes, &need_cap);
            if (st != HWCR_OK) {
                return st;
            }
        }
        if (need_cap > ch->slot_payload_cap) {
            return HWCR_ERR_BUF_TOO_SMALL;
        }
    }

    seq = ch->next_prod_seq;
    slot_id = (uint32_t)((seq - 1ULL) & 1ULL);
    aba = hwcr_derive_aba_nonce(ch->cfg.session_epoch, seq, ch->direction);

    /* Phase 1: Dekker acquire IDLE -> WRITING */
    st = hwcr_claim_produce(ch->ctrl[slot_id], &ch->cfg);
    if (st != HWCR_OK) {
        return st;
    }

    /* Phase 2: pack directly into WC burst slot (zero heap) */
    memset(&meta, 0, sizeof(meta));
    st = hwcr_codec_pack(src_elems, m_tokens, hidden_dim,
                         (ch->cfg.enable_q8_0 != 0U) ? 1 : 0,
                         0 /* strict finite in ring transport */,
                         ch->payload[slot_id], ch->slot_payload_cap, &meta);
    if (st != HWCR_OK) {
        /* Clean rollback: zero partial header & return slot to IDLE without publishing. */
        memset(ch->hdr[slot_id], 0, HWCR_HEADER_BYTES);
        hwcr_astore_u32_rel(&ch->ctrl[slot_id]->phase, HWCR_PHASE_IDLE);
        return st;
    }

    memset(&hdr, 0, sizeof(hdr));
    hdr.magic = HWCR_FRAME_MAGIC;
    hdr.version = HWCR_PROTO_VERSION;
    hdr.header_bytes = HWCR_HEADER_BYTES;
    hdr.seq = seq;
    hdr.aba_nonce = aba;
    hdr.slot_id = slot_id;
    hdr.direction = ch->direction;
    hdr.codec = meta.codec;
    hdr.flags = frame_flags | meta.flags;
    hdr.m_tokens = meta.m_tokens;
    hdr.hidden_dim = meta.hidden_dim;
    hdr.elem_count = meta.elem_count;
    hdr.payload_bytes = meta.payload_bytes;
    hdr.burst_bytes = meta.burst_bytes;
    hdr.q8_block_count = meta.q8_block_count;
    hdr.echo_seq = echo_seq;
    hdr.echo_aba_nonce = echo_aba_nonce;
    hdr.crc32c_payload = hwcr_crc32c(ch->payload[slot_id], (size_t)meta.payload_bytes);

    st = hwcr_header_encode(hdr_wire, &hdr);
    if (st != HWCR_OK) {
        memset(ch->hdr[slot_id], 0, HWCR_HEADER_BYTES);
        hwcr_astore_u32_rel(&ch->ctrl[slot_id]->phase, HWCR_PHASE_IDLE);
        return st;
    }
    hdr.crc32c_header = hwcr_get_le32(hdr_wire + 124);

    hwcr_burst_write_128(ch->hdr[slot_id], hdr_wire, HWCR_HEADER_BYTES, HWCR_HEADER_BYTES);
    hwcr_astore_u64_rel(&ch->ctrl[slot_id]->slot_seq, seq);
    hwcr_astore_u64_rel(&ch->ctrl[slot_id]->slot_aba, aba);
    hwcr_fence_rel();
    hwcr_astore_u32_rel(&ch->ctrl[slot_id]->phase, HWCR_PHASE_READY);

    ch->next_prod_seq = seq + 1ULL;
    ch->last_sent_seq = seq;
    ch->last_sent_aba = aba;
    if (out_hdr != NULL) {
        *out_hdr = hdr;
    }
    return HWCR_OK;
}

static hwcr_status_t hwcr_channel_recv_locked(hwcr_channel_t *ch,
                                              uint32_t slot_id,
                                              uint64_t expected_seq,
                                              uint64_t expected_aba_nonce,
                                              int check_echo,
                                              uint64_t expected_echo_seq,
                                              uint64_t expected_echo_aba,
                                              float *dst_elems,
                                              size_t dst_cap_elems,
                                              uint8_t *opt_scratch,
                                              size_t opt_scratch_cap,
                                              hwcr_frame_header_t *out_hdr,
                                              uint64_t *out_ack_seq,
                                              uint64_t *out_ack_aba) {
    uint64_t ctrl_seq = hwcr_aload_u64_acq(&ch->ctrl[slot_id]->slot_seq);
    uint64_t ctrl_aba = hwcr_aload_u64_acq(&ch->ctrl[slot_id]->slot_aba);
    uint8_t hdr_copy[HWCR_HEADER_BYTES];
    hwcr_frame_header_t hdr;
    const uint8_t *payload_src = ch->payload[slot_id];
    hwcr_status_t st;

    *out_ack_seq = ctrl_seq;
    *out_ack_aba = ctrl_aba;

    memcpy(hdr_copy, ch->hdr[slot_id], HWCR_HEADER_BYTES);
    st = hwcr_header_decode_verify(hdr_copy, &hdr);
    if (st != HWCR_OK) {
        return st;
    }
    *out_ack_seq = hdr.seq;
    *out_ack_aba = hdr.aba_nonce;

    /* Control-plane / header-plane consistency catches stale/desynced slots */
    if (ctrl_seq != hdr.seq) {
        return HWCR_ERR_SEQ_MISMATCH;
    }
    if (ctrl_aba != hdr.aba_nonce) {
        return HWCR_ERR_ABA_MISMATCH;
    }

    /* Optional single-read anti-TOCTOU burst snapshot into caller scratch */
    if (opt_scratch != NULL) {
        if (!hwcr_is_aligned_128(opt_scratch)) {
            return HWCR_ERR_MISALIGNED;
        }
        if (hdr.burst_bytes > ch->slot_payload_cap ||
            (hdr.burst_bytes & (HWCR_ALIGN_BYTES - 1U)) != 0U) {
            return HWCR_ERR_TRUNCATED;
        }
        if ((size_t)hdr.burst_bytes > opt_scratch_cap) {
            return HWCR_ERR_BUF_TOO_SMALL;
        }
        hwcr_burst_read_128(opt_scratch, ch->payload[slot_id], (size_t)hdr.burst_bytes);
        payload_src = opt_scratch;
    }

    if (!hwcr_is_aligned_128(ch->hdr[slot_id])) {
        return HWCR_ERR_MISALIGNED;
    }

    st = hwcr_slot_validate_and_decode_copy(hdr_copy,
                                            payload_src,
                                            ch->slot_payload_cap,
                                            slot_id,
                                            ch->direction,
                                            expected_seq,
                                            expected_aba_nonce,
                                            check_echo,
                                            expected_echo_seq,
                                            expected_echo_aba,
                                            dst_elems,
                                            dst_cap_elems,
                                            &hdr);
    if (st != HWCR_OK) {
        return st;
    }
    if (out_hdr != NULL) {
        *out_hdr = hdr;
    }
    return HWCR_OK;
}

hwcr_status_t hwcr_channel_recv(hwcr_channel_t *ch,
                                uint64_t expected_seq,
                                uint64_t expected_aba_nonce,
                                int check_echo,
                                uint64_t expected_echo_seq,
                                uint64_t expected_echo_aba,
                                float *dst_elems,
                                size_t dst_cap_elems,
                                uint8_t *opt_scratch,
                                size_t opt_scratch_cap,
                                hwcr_frame_header_t *out_hdr) {
    uint64_t eff_seq;
    uint64_t eff_aba;
    uint32_t slot_id;
    uint64_t ack_seq = 0ULL;
    uint64_t ack_aba = 0ULL;
    hwcr_status_t st;

    if (ch == NULL || dst_elems == NULL) {
        return HWCR_ERR_INVALID_ARG;
    }
    eff_seq = (expected_seq == 0ULL) ? ch->next_cons_seq : expected_seq;
    if (eff_seq == 0ULL || eff_seq == UINT64_MAX) {
        return HWCR_ERR_SEQ_MISMATCH;
    }
    eff_aba = (expected_aba_nonce == 0ULL)
        ? hwcr_derive_aba_nonce(ch->cfg.session_epoch, eff_seq, ch->direction)
        : expected_aba_nonce;
    slot_id = (uint32_t)((eff_seq - 1ULL) & 1ULL);

    /* Phase 3 entry: Dekker acquire READY -> CONSUMING */
    st = hwcr_claim_consume(ch->ctrl[slot_id], &ch->cfg);
    if (st != HWCR_OK) {
        return st;
    }

    st = hwcr_channel_recv_locked(ch, slot_id, eff_seq, eff_aba,
                                  check_echo, expected_echo_seq, expected_echo_aba,
                                  dst_elems, dst_cap_elems,
                                  opt_scratch, opt_scratch_cap,
                                  out_hdr, &ack_seq, &ack_aba);
    hwcr_release_consume(ch->ctrl[slot_id], ack_seq, ack_aba, st);

    if (st == HWCR_OK) {
        ch->next_cons_seq = eff_seq + 1ULL;
    }
    return st;
}

/* =========================================================================
 * Bidirectional ping-pong wrappers (bit-exact wire echo preserving Q8_0)
 * ========================================================================= */
hwcr_status_t hwcr_pingpong_init(hwcr_pingpong_t *pp,
                                 uint8_t *fwd_mem_128,
                                 size_t fwd_mem_bytes,
                                 uint8_t *echo_mem_128,
                                 size_t echo_mem_bytes,
                                 size_t slot_payload_cap,
                                 const hwcr_config_t *cfg) {
    hwcr_status_t st;
    if (pp == NULL) {
        return HWCR_ERR_INVALID_ARG;
    }
    st = hwcr_channel_init(&pp->fwd, fwd_mem_128, fwd_mem_bytes,
                           slot_payload_cap, HWCR_DIR_FWD, cfg);
    if (st != HWCR_OK) {
        return st;
    }
    st = hwcr_channel_init(&pp->echo, echo_mem_128, echo_mem_bytes,
                           slot_payload_cap, HWCR_DIR_ECHO, cfg);
    return st;
}

hwcr_status_t hwcr_pingpong_send_fwd(hwcr_pingpong_t *pp,
                                     const float *src_elems,
                                     uint32_t m_tokens,
                                     uint32_t hidden_dim,
                                     hwcr_frame_header_t *out_fwd_hdr) {
    if (pp == NULL) {
        return HWCR_ERR_INVALID_ARG;
    }
    return hwcr_channel_send(&pp->fwd, src_elems, m_tokens, hidden_dim,
                             HWCR_FLAG_ECHO_REQ, 0ULL, 0ULL, out_fwd_hdr);
}

hwcr_status_t hwcr_pingpong_recv_and_echo(hwcr_pingpong_t *pp,
                                          float *work_elems,
                                          size_t work_cap_elems,
                                          uint8_t *opt_scratch,
                                          size_t opt_scratch_cap,
                                          hwcr_frame_header_t *out_fwd_hdr,
                                          hwcr_frame_header_t *out_echo_hdr) {
    uint64_t fwd_seq;
    uint64_t fwd_aba;
    uint32_t fwd_slot;
    uint64_t ack_seq = 0ULL;
    uint64_t ack_aba = 0ULL;
    hwcr_frame_header_t fwd_hdr;
    hwcr_frame_header_t echo_hdr;
    uint64_t echo_seq;
    uint64_t echo_aba;
    uint32_t echo_slot;
    const uint8_t *wire_src;
    hwcr_status_t st;

    if (pp == NULL || work_elems == NULL) {
        return HWCR_ERR_INVALID_ARG;
    }
    fwd_seq = pp->fwd.next_cons_seq;
    if (fwd_seq == 0ULL || fwd_seq == UINT64_MAX) {
        return HWCR_ERR_SEQ_MISMATCH;
    }
    fwd_aba = hwcr_derive_aba_nonce(pp->fwd.cfg.session_epoch, fwd_seq, HWCR_DIR_FWD);
    fwd_slot = (uint32_t)((fwd_seq - 1ULL) & 1ULL);

    /* Lock order: always fwd -> echo */
    st = hwcr_claim_consume(pp->fwd.ctrl[fwd_slot], &pp->fwd.cfg);
    if (st != HWCR_OK) {
        return st;
    }

    memset(&fwd_hdr, 0, sizeof(fwd_hdr));
    st = hwcr_channel_recv_locked(&pp->fwd, fwd_slot, fwd_seq, fwd_aba,
                                  0, 0ULL, 0ULL,
                                  work_elems, work_cap_elems,
                                  opt_scratch, opt_scratch_cap,
                                  &fwd_hdr, &ack_seq, &ack_aba);
    if (st != HWCR_OK) {
        hwcr_release_consume(pp->fwd.ctrl[fwd_slot], ack_seq, ack_aba, st);
        return st;
    }
    if ((fwd_hdr.flags & HWCR_FLAG_ECHO_REQ) == 0U) {
        hwcr_release_consume(pp->fwd.ctrl[fwd_slot], ack_seq, ack_aba, HWCR_ERR_BAD_HEADER);
        return HWCR_ERR_BAD_HEADER;
    }

    echo_seq = pp->echo.next_prod_seq;
    if (echo_seq == 0ULL || echo_seq == UINT64_MAX) {
        hwcr_release_consume(pp->fwd.ctrl[fwd_slot], ack_seq, ack_aba, HWCR_ERR_OVERFLOW);
        return HWCR_ERR_OVERFLOW;
    }
    echo_aba = hwcr_derive_aba_nonce(pp->echo.cfg.session_epoch, echo_seq, HWCR_DIR_ECHO);
    echo_slot = (uint32_t)((echo_seq - 1ULL) & 1ULL);

    st = hwcr_claim_produce(pp->echo.ctrl[echo_slot], &pp->echo.cfg);
    if (st != HWCR_OK) {
        hwcr_release_consume(pp->fwd.ctrl[fwd_slot], ack_seq, ack_aba, st);
        return st;
    }

    /* Echo exact validated wire bytes to preserve bit-exact CRC-32C even for Q8_0. */
    wire_src = (opt_scratch != NULL) ? opt_scratch : pp->fwd.payload[fwd_slot];
    echo_hdr = fwd_hdr;
    echo_hdr.flags = (fwd_hdr.flags & ~HWCR_FLAG_ECHO_REQ) | HWCR_FLAG_ECHO_ACK;
    echo_hdr.echo_seq = fwd_hdr.seq;
    echo_hdr.echo_aba_nonce = fwd_hdr.aba_nonce;

    st = hwcr_publish_wire_frame(&pp->echo, echo_slot, echo_seq, echo_aba,
                                 wire_src, &echo_hdr, out_echo_hdr);
    if (st != HWCR_OK) {
        memset(pp->echo.hdr[echo_slot], 0, HWCR_HEADER_BYTES);
        hwcr_astore_u32_rel(&pp->echo.ctrl[echo_slot]->phase, HWCR_PHASE_IDLE);
        hwcr_release_consume(pp->fwd.ctrl[fwd_slot], ack_seq, ack_aba, st);
        return st;
    }

    hwcr_release_consume(pp->fwd.ctrl[fwd_slot], ack_seq, ack_aba, HWCR_OK);
    pp->fwd.next_cons_seq = fwd_seq + 1ULL;
    if (out_fwd_hdr != NULL) {
        *out_fwd_hdr = fwd_hdr;
    }
    return HWCR_OK;
}

hwcr_status_t hwcr_pingpong_recv_echo(hwcr_pingpong_t *pp,
                                      const hwcr_frame_header_t *sent_fwd_hdr,
                                      int verify_payload_crc,
                                      float *dst_elems,
                                      size_t dst_cap_elems,
                                      uint8_t *opt_scratch,
                                      size_t opt_scratch_cap,
                                      hwcr_frame_header_t *out_echo_hdr) {
    uint64_t echo_seq;
    uint64_t echo_aba;
    uint32_t echo_slot;
    uint64_t ack_seq = 0ULL;
    uint64_t ack_aba = 0ULL;
    hwcr_frame_header_t echo_hdr;
    hwcr_status_t st;

    if (pp == NULL || sent_fwd_hdr == NULL || dst_elems == NULL) {
        return HWCR_ERR_INVALID_ARG;
    }
    echo_seq = pp->echo.next_cons_seq;
    if (echo_seq == 0ULL || echo_seq == UINT64_MAX) {
        return HWCR_ERR_SEQ_MISMATCH;
    }
    echo_aba = hwcr_derive_aba_nonce(pp->echo.cfg.session_epoch, echo_seq, HWCR_DIR_ECHO);
    echo_slot = (uint32_t)((echo_seq - 1ULL) & 1ULL);

    st = hwcr_claim_consume(pp->echo.ctrl[echo_slot], &pp->echo.cfg);
    if (st != HWCR_OK) {
        return st;
    }

    /* Validate header/echo match BEFORE writing dst_elems! */
    memset(&echo_hdr, 0, sizeof(echo_hdr));
    {
        uint64_t ctrl_seq = hwcr_aload_u64_acq(&pp->echo.ctrl[echo_slot]->slot_seq);
        uint64_t ctrl_aba = hwcr_aload_u64_acq(&pp->echo.ctrl[echo_slot]->slot_aba);
        uint8_t hdr_copy[HWCR_HEADER_BYTES];
        ack_seq = ctrl_seq;
        ack_aba = ctrl_aba;
        memcpy(hdr_copy, pp->echo.hdr[echo_slot], HWCR_HEADER_BYTES);
        st = hwcr_header_decode_verify(hdr_copy, &echo_hdr);
        if (st == HWCR_OK) {
            ack_seq = echo_hdr.seq;
            ack_aba = echo_hdr.aba_nonce;
            if (verify_payload_crc != 0) {
                if (echo_hdr.codec != sent_fwd_hdr->codec ||
                    echo_hdr.m_tokens != sent_fwd_hdr->m_tokens ||
                    echo_hdr.hidden_dim != sent_fwd_hdr->hidden_dim ||
                    echo_hdr.payload_bytes != sent_fwd_hdr->payload_bytes ||
                    echo_hdr.crc32c_payload != sent_fwd_hdr->crc32c_payload) {
                    st = HWCR_ERR_ECHO_MISMATCH;
                }
            }
        }
        if (st != HWCR_OK) {
            hwcr_release_consume(pp->echo.ctrl[echo_slot], ack_seq, ack_aba, st);
            return st;
        }
    }

    st = hwcr_channel_recv_locked(&pp->echo, echo_slot, echo_seq, echo_aba,
                                  1 /* verify echo metadata */,
                                  sent_fwd_hdr->seq, sent_fwd_hdr->aba_nonce,
                                  dst_elems, dst_cap_elems,
                                  opt_scratch, opt_scratch_cap,
                                  &echo_hdr, &ack_seq, &ack_aba);
    hwcr_release_consume(pp->echo.ctrl[echo_slot], ack_seq, ack_aba, st);

    if (st == HWCR_OK) {
        pp->echo.next_cons_seq = echo_seq + 1ULL;
        if (out_echo_hdr != NULL) {
            *out_echo_hdr = echo_hdr;
        }
    }
    return st;
}
