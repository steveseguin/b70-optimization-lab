/*
 * SPDX-License-Identifier: MIT-0
 *
 * k14_vocab_copyro.c — Pure freestanding ISO C99, zero-heap, zero-libm
 * reference implementation for BACKLOG ticket K14 (Common-Vocab MTP Drafting
 * + Locale/Script Safety Auto-Disable + CoPyro Bounded Suffix Matcher).
 */

#include "k14_vocab_copyro.h"

#include <limits.h>

/* ---- ISO C99 Compile-Time Layout Assertions ---- */
#define K14_STATIC_ASSERT(cond, name) \
    typedef char k14_sa_##name[(cond) ? 1 : -1]

K14_STATIC_ASSERT(CHAR_BIT == 8, char_bit_is_8);
K14_STATIC_ASSERT(sizeof(float) == 4u, float_is_32bit);
K14_STATIC_ASSERT(sizeof(uint32_t) == 4u, uint32_is_32bit);
K14_STATIC_ASSERT(sizeof(uint64_t) == 8u, uint64_is_64bit);
K14_STATIC_ASSERT(sizeof(k14_copyro_entry_t) == 16u, copyro_entry_is_16b);
K14_STATIC_ASSERT(K14_NODE_FLAG_COPY_SUFFIX == 0x02u, copy_suffix_bit1);

/* ---- Rolling Hash Constants (odd golden-ratio multiplier mod 2^64) ---- */
#define K14_HASH_MULT   UINT64_C(0x9E3779B97F4A7C15)
#define K14_SMIX_C1     UINT64_C(0xBF58476D1CE4E5B9)
#define K14_SMIX_C2     UINT64_C(0x94D049BB133111EB)

/* ---- Strict-Aliasing-Safe Binary32 Helpers (zero <math.h>/<string.h>) ---- */

static uint32_t k14_f32_to_bits(float v) {
    uint32_t u = 0u;
    unsigned char *dst = (unsigned char *)&u;
    const unsigned char *src = (const unsigned char *)&v;
    dst[0] = src[0];
    dst[1] = src[1];
    dst[2] = src[2];
    dst[3] = src[3];
    return u;
}

static float k14_bits_to_f32(uint32_t u) {
    float v = 0.0f;
    unsigned char *dst = (unsigned char *)&v;
    const unsigned char *src = (const unsigned char *)&u;
    dst[0] = src[0];
    dst[1] = src[1];
    dst[2] = src[2];
    dst[3] = src[3];
    return v;
}

static int k14_bits_is_nan(uint32_t u) {
    return (u & 0x7FFFFFFFu) > K14_BITS_POS_INF;
}

static int k14_bits_is_finite(uint32_t u) {
    return (u & 0x7FFFFFFFu) < K14_BITS_POS_INF;
}

static uint32_t k14_bits_canon_zero(uint32_t u) {
    return (u == K14_BITS_NEG_ZERO) ? K14_BITS_POS_ZERO : u;
}

static int k14_is_pow2_u32(uint32_t x) {
    return (x != 0u) && ((x & (x - 1u)) == 0u);
}

static uint64_t k14_avalanche64(uint64_t x) {
    x ^= (x >> 30);
    x *= K14_SMIX_C1;
    x ^= (x >> 27);
    x *= K14_SMIX_C2;
    x ^= (x >> 31);
    return x;
}

static uint64_t k14_hash_mask_from_bits(uint32_t bits) {
    if (bits >= 64u) {
        return ~UINT64_C(0);
    }
    return (UINT64_C(1) << bits) - UINT64_C(1);
}

static int k14_permille_ge(uint64_t num, uint64_t den, uint32_t permille) {
    if (den == 0u) {
        return 0;
    }
    if (permille == 0u) {
        return 1;
    }
    if (num <= (UINT64_C(0xFFFFFFFFFFFFFFFF) / UINT64_C(1000)) &&
        den <= (UINT64_C(0xFFFFFFFFFFFFFFFF) / (uint64_t)permille)) {
        return (num * UINT64_C(1000)) >= (den * (uint64_t)permille);
    }
    /* Overflow-safe fallback for extreme 64-bit counters */
    {
        uint64_t q = den / UINT64_C(1000);
        uint64_t r = den % UINT64_C(1000);
        uint64_t p = (uint64_t)permille;
        uint64_t rhs_q = q * p;
        uint64_t rhs_r = (r * p + UINT64_C(999)) / UINT64_C(1000);
        if (rhs_q > UINT64_C(0xFFFFFFFFFFFFFFFF) - rhs_r) {
            return 0;
        }
        return num >= (rhs_q + rhs_r);
    }
}

/* ---- Status Strings ---- */

const char *k14_status_str(k14_status_t st) {
    switch (st) {
        case K14_OK:                  return "K14_OK";
        case K14_ERR_NULL:            return "K14_ERR_NULL";
        case K14_ERR_NOT_INIT:        return "K14_ERR_NOT_INIT";
        case K14_ERR_BAD_VOCAB:       return "K14_ERR_BAD_VOCAB";
        case K14_ERR_BAD_CFG:         return "K14_ERR_BAD_CFG";
        case K14_ERR_BAD_LEN:         return "K14_ERR_BAD_LEN";
        case K14_ERR_OUT_OF_RANGE:    return "K14_ERR_OUT_OF_RANGE";
        case K14_ERR_DUP_TOKEN:       return "K14_ERR_DUP_TOKEN";
        case K14_ERR_OOV:             return "K14_ERR_OOV";
        case K14_ERR_LOCALE_DISABLED: return "K14_ERR_LOCALE_DISABLED";
        case K14_ERR_NAN_LOGIT:       return "K14_ERR_NAN_LOGIT";
        case K14_ERR_BAD_PARAM:       return "K14_ERR_BAD_PARAM";
        case K14_ERR_OVERFLOW:        return "K14_ERR_OVERFLOW";
    }
    return "K14_ERR_UNKNOWN";
}

/* ---- Locale / Script Safety Detector ---- */

k14_locale_cfg_t k14_locale_default_cfg(void) {
    k14_locale_cfg_t cfg;
    cfg.script_abs_limit = 4u;
    cfg.script_max_permille = 20u;       /* 2.0% */
    cfg.min_script_samples = 1u;         /* trip immediately on short CJK/script */
    cfg.non_ascii_max_permille = 80u;    /* 8.0% */
    cfg.min_non_ascii_samples = 16u;
    cfg.invalid_utf8_limit = 1u;         /* fail-safe on legacy/corrupt bytes */
    cfg.max_consec_oov = 3u;
    cfg.max_oov_rate_permille = 150u;    /* 15.0% */
    cfg.min_oov_samples = 16u;
    cfg.latch_disable = 1u;
    return cfg;
}

static int k14_locale_cfg_valid(const k14_locale_cfg_t *cfg) {
    if (cfg->script_max_permille > 1000u) {
        return 0;
    }
    if (cfg->non_ascii_max_permille > 1000u) {
        return 0;
    }
    if (cfg->max_oov_rate_permille > 1000u) {
        return 0;
    }
    return 1;
}

static void k14_locale_clear_counters(k14_locale_state_t *state) {
    state->disabled = state->manual_disabled ? 1u : 0u;
    state->disable_reason = state->manual_disabled ? K14_DIS_MANUAL : K14_DIS_NONE;
    state->total_cp_count = 0u;
    state->non_ascii_cp_count = 0u;
    state->script_cp_count = 0u;
    state->cjk_count = 0u;
    state->hangul_count = 0u;
    state->kana_count = 0u;
    state->arabic_count = 0u;
    state->cyrillic_count = 0u;
    state->indic_count = 0u;
    state->invalid_utf8_bytes = 0u;
    state->total_tokens = 0u;
    state->oov_tokens = 0u;
    state->consec_oov = 0u;
    state->utf8_pend[0] = 0u;
    state->utf8_pend[1] = 0u;
    state->utf8_pend[2] = 0u;
    state->utf8_pend[3] = 0u;
    state->utf8_pend_len = 0u;
    state->_pad[0] = 0u;
    state->_pad[1] = 0u;
    state->_pad[2] = 0u;
}

k14_status_t k14_locale_init(k14_locale_state_t *state,
                             const k14_locale_cfg_t *cfg) {
    k14_locale_cfg_t chosen;
    if (state == NULL) {
        return K14_ERR_NULL;
    }
    chosen = (cfg != NULL) ? *cfg : k14_locale_default_cfg();
    if (!k14_locale_cfg_valid(&chosen)) {
        state->initialized = 0u;
        state->disabled = 1u;
        return K14_ERR_BAD_CFG;
    }
    state->cfg = chosen;
    state->manual_disabled = 0u;
    k14_locale_clear_counters(state);
    state->initialized = K14_MAGIC_LOCALE;
    return K14_OK;
}

k14_status_t k14_locale_reset(k14_locale_state_t *state) {
    if (state == NULL) {
        return K14_ERR_NULL;
    }
    if (state->initialized != K14_MAGIC_LOCALE) {
        return K14_ERR_NOT_INIT;
    }
    k14_locale_clear_counters(state);
    return K14_OK;
}

static uint32_t k14_classify_script_bits(uint32_t cp) {
    /* Kana (check halfwidth Katakana before general fullwidth/CJK compat) */
    if ((cp >= 0x3040u && cp <= 0x309Fu) ||
        (cp >= 0x30A0u && cp <= 0x30FFu) ||
        (cp >= 0x31F0u && cp <= 0x31FFu) ||
        (cp >= 0xFF65u && cp <= 0xFF9Fu) ||
        (cp >= 0x1B000u && cp <= 0x1B16Fu)) {
        return K14_DIS_KANA;
    }
    /* Hangul (check halfwidth Hangul before general fullwidth/CJK compat) */
    if ((cp >= 0x1100u && cp <= 0x11FFu) ||
        (cp >= 0x3130u && cp <= 0x318Fu) ||
        (cp >= 0xA960u && cp <= 0xA97Fu) ||
        (cp >= 0xAC00u && cp <= 0xD7AFu) ||
        (cp >= 0xD7B0u && cp <= 0xD7FFu) ||
        (cp >= 0xFFA0u && cp <= 0xFFDCu)) {
        return K14_DIS_HANGUL;
    }
    /* CJK (Han, radicals, CJK symbols/punct, compat, fullwidth, Ext A-H) */
    if ((cp >= 0x2E80u && cp <= 0x2EFFu) ||
        (cp >= 0x2F00u && cp <= 0x2FDFu) ||
        (cp >= 0x3000u && cp <= 0x303Fu) ||
        (cp >= 0x3400u && cp <= 0x4DBFu) ||
        (cp >= 0x4E00u && cp <= 0x9FFFu) ||
        (cp >= 0xF900u && cp <= 0xFAFFu) ||
        (cp >= 0xFE30u && cp <= 0xFE4Fu) ||
        (cp >= 0xFF00u && cp <= 0xFF64u) ||
        (cp >= 0xFFE0u && cp <= 0xFFEFu) ||
        (cp >= 0x20000u && cp <= 0x2EBEFu) ||
        (cp >= 0x30000u && cp <= 0x323AFu)) {
        return K14_DIS_CJK;
    }
    /* Arabic (excl. 0xFEFF BOM) */
    if ((cp >= 0x0600u && cp <= 0x06FFu) ||
        (cp >= 0x0750u && cp <= 0x077Fu) ||
        (cp >= 0x0870u && cp <= 0x08FFu) ||
        (cp >= 0xFB50u && cp <= 0xFDFFu) ||
        (cp >= 0xFE70u && cp <= 0xFEFEu)) {
        return K14_DIS_ARABIC;
    }
    /* Cyrillic */
    if ((cp >= 0x0400u && cp <= 0x052Fu) ||
        (cp >= 0x1C80u && cp <= 0x1C8Fu) ||
        (cp >= 0x2DE0u && cp <= 0x2DFFu) ||
        (cp >= 0xA640u && cp <= 0xA69Fu) ||
        (cp >= 0x1E030u && cp <= 0x1E08Fu)) {
        return K14_DIS_CYRILLIC;
    }
    /* Indic (Devanagari..Malayalam, Sinhala, Vedic, Devanagari Ext) */
    if ((cp >= 0x0900u && cp <= 0x0DFFu) ||
        (cp >= 0x1CD0u && cp <= 0x1CFFu) ||
        (cp >= 0xA8E0u && cp <= 0xA8FFu)) {
        return K14_DIS_INDIC;
    }
    return K14_DIS_NONE;
}

static uint32_t k14_script_reasons_present(const k14_locale_state_t *s) {
    uint32_t r = K14_DIS_NONE;
    if (s->cjk_count > 0u)      { r |= K14_DIS_CJK; }
    if (s->hangul_count > 0u)   { r |= K14_DIS_HANGUL; }
    if (s->kana_count > 0u)     { r |= K14_DIS_KANA; }
    if (s->arabic_count > 0u)   { r |= K14_DIS_ARABIC; }
    if (s->cyrillic_count > 0u) { r |= K14_DIS_CYRILLIC; }
    if (s->indic_count > 0u)    { r |= K14_DIS_INDIC; }
    return r;
}

static void k14_locale_reevaluate(k14_locale_state_t *s) {
    uint32_t reasons = K14_DIS_NONE;
    if (s->manual_disabled != 0u) {
        reasons |= K14_DIS_MANUAL;
    }
    if (s->cfg.script_abs_limit > 0u &&
        s->script_cp_count >= (uint64_t)s->cfg.script_abs_limit) {
        reasons |= k14_script_reasons_present(s);
    }
    if (s->total_cp_count >= (uint64_t)s->cfg.min_script_samples &&
        s->script_cp_count > 0u &&
        k14_permille_ge(s->script_cp_count, s->total_cp_count,
                        s->cfg.script_max_permille)) {
        reasons |= k14_script_reasons_present(s);
    }
    if (s->total_cp_count >= (uint64_t)s->cfg.min_non_ascii_samples &&
        s->non_ascii_cp_count > 0u &&
        k14_permille_ge(s->non_ascii_cp_count, s->total_cp_count,
                        s->cfg.non_ascii_max_permille)) {
        reasons |= K14_DIS_NON_ASCII;
    }
    if (s->cfg.invalid_utf8_limit > 0u &&
        s->invalid_utf8_bytes >= (uint64_t)s->cfg.invalid_utf8_limit) {
        reasons |= K14_DIS_INVALID_UTF8;
    }
    if (s->cfg.max_consec_oov > 0u &&
        s->consec_oov >= s->cfg.max_consec_oov) {
        reasons |= K14_DIS_CONSEC_OOV;
    }
    if (s->total_tokens >= (uint64_t)s->cfg.min_oov_samples &&
        s->oov_tokens > 0u &&
        k14_permille_ge(s->oov_tokens, s->total_tokens,
                        s->cfg.max_oov_rate_permille)) {
        reasons |= K14_DIS_OOV_RATE;
    }

    if (s->cfg.latch_disable != 0u) {
        s->disable_reason |= reasons;
        if (s->disable_reason != K14_DIS_NONE) {
            s->disabled = 1u;
        }
    } else {
        s->disable_reason = reasons;
        s->disabled = (reasons != K14_DIS_NONE) ? 1u : 0u;
    }
}

k14_status_t k14_locale_set_manual_disable(k14_locale_state_t *state,
                                           int disable) {
    if (state == NULL) {
        return K14_ERR_NULL;
    }
    if (state->initialized != K14_MAGIC_LOCALE) {
        return K14_ERR_NOT_INIT;
    }
    state->manual_disabled = (disable != 0) ? 1u : 0u;
    if (state->manual_disabled != 0u) {
        state->disable_reason |= K14_DIS_MANUAL;
        state->disabled = 1u;
    } else if (state->cfg.latch_disable != 0u) {
        state->disable_reason &= ~K14_DIS_MANUAL;
        state->disabled = (state->disable_reason != K14_DIS_NONE) ? 1u : 0u;
    } else {
        k14_locale_reevaluate(state);
    }
    return K14_OK;
}

static void k14_locale_record_cp(k14_locale_state_t *s, uint32_t cp) {
    uint32_t script_bit;
    s->total_cp_count += 1u;
    if (cp >= 0x80u) {
        s->non_ascii_cp_count += 1u;
        script_bit = k14_classify_script_bits(cp);
        if (script_bit != K14_DIS_NONE) {
            s->script_cp_count += 1u;
            if (script_bit == K14_DIS_CJK)           { s->cjk_count += 1u; }
            else if (script_bit == K14_DIS_HANGUL)   { s->hangul_count += 1u; }
            else if (script_bit == K14_DIS_KANA)     { s->kana_count += 1u; }
            else if (script_bit == K14_DIS_ARABIC)   { s->arabic_count += 1u; }
            else if (script_bit == K14_DIS_CYRILLIC) { s->cyrillic_count += 1u; }
            else if (script_bit == K14_DIS_INDIC)    { s->indic_count += 1u; }
        }
    }
}

static void k14_locale_record_invalid_byte(k14_locale_state_t *s) {
    s->invalid_utf8_bytes += 1u;
    s->total_cp_count += 1u;
    s->non_ascii_cp_count += 1u;
}

static int k14_is_cont(uint8_t b) {
    return (b & 0xC0u) == 0x80u;
}

static void k14_pend_shift1(k14_locale_state_t *s) {
    uint8_t i;
    if (s->utf8_pend_len == 0u) {
        return;
    }
    for (i = 1u; i < s->utf8_pend_len; ++i) {
        s->utf8_pend[i - 1u] = s->utf8_pend[i];
    }
    s->utf8_pend_len = (uint8_t)(s->utf8_pend_len - 1u);
}

/* Drains all complete or definitively invalid sequences from utf8_pend. */
static void k14_utf8_drain(k14_locale_state_t *s, int flush_all) {
    while (s->utf8_pend_len > 0u) {
        uint8_t b0 = s->utf8_pend[0];
        if (b0 <= 0x7Fu) {
            k14_locale_record_cp(s, (uint32_t)b0);
            k14_pend_shift1(s);
            continue;
        }
        if (b0 >= 0xC2u && b0 <= 0xDFu) {
            if (s->utf8_pend_len < 2u) {
                if (flush_all) {
                    k14_locale_record_invalid_byte(s);
                    k14_pend_shift1(s);
                    continue;
                }
                break;
            }
            if (!k14_is_cont(s->utf8_pend[1])) {
                k14_locale_record_invalid_byte(s);
                k14_pend_shift1(s);
                continue;
            }
            {
                uint32_t cp = (((uint32_t)(b0 & 0x1Fu)) << 6) |
                               ((uint32_t)(s->utf8_pend[1] & 0x3Fu));
                k14_locale_record_cp(s, cp);
                s->utf8_pend_len = 0u;
            }
            continue;
        }
        if (b0 >= 0xE0u && b0 <= 0xEFu) {
            if (s->utf8_pend_len >= 2u) {
                uint8_t b1 = s->utf8_pend[1];
                int b1_ok = 0;
                if (b0 == 0xE0u) {
                    b1_ok = (b1 >= 0xA0u && b1 <= 0xBFu);
                } else if (b0 == 0xEDu) {
                    b1_ok = (b1 >= 0x80u && b1 <= 0x9Fu);
                } else {
                    b1_ok = k14_is_cont(b1);
                }
                if (!b1_ok) {
                    k14_locale_record_invalid_byte(s);
                    k14_pend_shift1(s);
                    continue;
                }
            }
            if (s->utf8_pend_len < 3u) {
                if (flush_all) {
                    k14_locale_record_invalid_byte(s);
                    k14_pend_shift1(s);
                    continue;
                }
                break;
            }
            if (!k14_is_cont(s->utf8_pend[2])) {
                k14_locale_record_invalid_byte(s);
                k14_pend_shift1(s);
                continue;
            }
            {
                uint32_t cp = (((uint32_t)(b0 & 0x0Fu)) << 12) |
                              (((uint32_t)(s->utf8_pend[1] & 0x3Fu)) << 6) |
                               ((uint32_t)(s->utf8_pend[2] & 0x3Fu));
                k14_locale_record_cp(s, cp);
                s->utf8_pend_len = 0u;
            }
            continue;
        }
        if (b0 >= 0xF0u && b0 <= 0xF4u) {
            if (s->utf8_pend_len >= 2u) {
                uint8_t b1 = s->utf8_pend[1];
                int b1_ok = 0;
                if (b0 == 0xF0u) {
                    b1_ok = (b1 >= 0x90u && b1 <= 0xBFu);
                } else if (b0 == 0xF4u) {
                    b1_ok = (b1 >= 0x80u && b1 <= 0x8Fu);
                } else {
                    b1_ok = k14_is_cont(b1);
                }
                if (!b1_ok) {
                    k14_locale_record_invalid_byte(s);
                    k14_pend_shift1(s);
                    continue;
                }
            }
            if (s->utf8_pend_len >= 3u && !k14_is_cont(s->utf8_pend[2])) {
                k14_locale_record_invalid_byte(s);
                k14_pend_shift1(s);
                continue;
            }
            if (s->utf8_pend_len < 4u) {
                if (flush_all) {
                    k14_locale_record_invalid_byte(s);
                    k14_pend_shift1(s);
                    continue;
                }
                break;
            }
            if (!k14_is_cont(s->utf8_pend[3])) {
                k14_locale_record_invalid_byte(s);
                k14_pend_shift1(s);
                continue;
            }
            {
                uint32_t cp = (((uint32_t)(b0 & 0x07u)) << 18) |
                              (((uint32_t)(s->utf8_pend[1] & 0x3Fu)) << 12) |
                              (((uint32_t)(s->utf8_pend[2] & 0x3Fu)) << 6) |
                               ((uint32_t)(s->utf8_pend[3] & 0x3Fu));
                k14_locale_record_cp(s, cp);
                s->utf8_pend_len = 0u;
            }
            continue;
        }
        /* Invalid lead byte: 0x80..0xC1 or 0xF5..0xFF */
        k14_locale_record_invalid_byte(s);
        k14_pend_shift1(s);
    }
}

k14_status_t k14_locale_update_utf8(k14_locale_state_t *state,
                                    const uint8_t *utf8_bytes,
                                    size_t byte_len) {
    size_t i;
    if (state == NULL) {
        return K14_ERR_NULL;
    }
    if (state->initialized != K14_MAGIC_LOCALE) {
        return K14_ERR_NOT_INIT;
    }
    if (byte_len == 0u) {
        return K14_OK;
    }
    if (utf8_bytes == NULL) {
        return K14_ERR_NULL;
    }
    if ((uint64_t)byte_len > UINT64_C(0xFFFFFFFFFFFFFFFF) - state->total_cp_count) {
        return K14_ERR_OVERFLOW;
    }
    for (i = 0u; i < byte_len; ++i) {
        state->utf8_pend[state->utf8_pend_len] = utf8_bytes[i];
        state->utf8_pend_len = (uint8_t)(state->utf8_pend_len + 1u);
        k14_utf8_drain(state, 0);
        if (state->utf8_pend_len >= 4u) {
            /* Defensive invariant: drain always consumes or rejects by len 4 */
            k14_locale_record_invalid_byte(state);
            k14_pend_shift1(state);
            k14_utf8_drain(state, 0);
        }
    }
    k14_locale_reevaluate(state);
    return K14_OK;
}

k14_status_t k14_locale_flush_utf8(k14_locale_state_t *state) {
    if (state == NULL) {
        return K14_ERR_NULL;
    }
    if (state->initialized != K14_MAGIC_LOCALE) {
        return K14_ERR_NOT_INIT;
    }
    k14_utf8_drain(state, 1);
    k14_locale_reevaluate(state);
    return K14_OK;
}

k14_status_t k14_locale_record_token(k14_locale_state_t *state,
                                     const k14_vocab_map_t *map,
                                     uint32_t full_token_id) {
    if (state == NULL || map == NULL) {
        return K14_ERR_NULL;
    }
    if (state->initialized != K14_MAGIC_LOCALE ||
        map->initialized != K14_MAGIC_VOCAB) {
        return K14_ERR_NOT_INIT;
    }
    if (full_token_id >= map->full_vocab_size) {
        return K14_ERR_OUT_OF_RANGE;
    }
    if (state->total_tokens == UINT64_C(0xFFFFFFFFFFFFFFFF)) {
        return K14_ERR_OVERFLOW;
    }
    state->total_tokens += 1u;
    if (map->full_to_compact[full_token_id] == K14_OOV_SENTINEL) {
        state->oov_tokens += 1u;
        if (state->consec_oov < UINT32_MAX) {
            state->consec_oov += 1u;
        }
    } else {
        state->consec_oov = 0u;
    }
    k14_locale_reevaluate(state);
    return K14_OK;
}

int k14_locale_is_common_vocab_enabled(const k14_locale_state_t *state) {
    if (state == NULL || state->initialized != K14_MAGIC_LOCALE) {
        return 0;
    }
    return (state->disabled == 0u) ? 1 : 0;
}

/* ---- Common-Vocab Mapping, Drafting & Exact Verify ---- */

k14_status_t k14_vocab_init(k14_vocab_map_t *map,
                            uint32_t full_vocab_size,
                            uint32_t common_vocab_size,
                            const uint32_t *compact_to_full,
                            uint32_t *full_to_compact_ws) {
    uint32_t i;
    if (map == NULL) {
        return K14_ERR_NULL;
    }
    map->initialized = 0u;
    map->full_vocab_size = 0u;
    map->common_vocab_size = 0u;
    map->compact_to_full = NULL;
    map->full_to_compact = NULL;

    if (compact_to_full == NULL || full_to_compact_ws == NULL) {
        return K14_ERR_NULL;
    }
    if (full_vocab_size == 0u || full_vocab_size > K14_MAX_FULL_VOCAB) {
        return K14_ERR_BAD_VOCAB;
    }
    if (common_vocab_size == 0u || common_vocab_size > K14_MAX_MTP_VOCAB ||
        common_vocab_size > full_vocab_size) {
        return K14_ERR_BAD_VOCAB;
    }
    /* Validate all IDs in bounds before touching full_to_compact_ws */
    for (i = 0u; i < common_vocab_size; ++i) {
        if (compact_to_full[i] >= full_vocab_size) {
            return K14_ERR_OUT_OF_RANGE;
        }
    }
    for (i = 0u; i < full_vocab_size; ++i) {
        full_to_compact_ws[i] = K14_OOV_SENTINEL;
    }
    for (i = 0u; i < common_vocab_size; ++i) {
        uint32_t fid = compact_to_full[i];
        if (full_to_compact_ws[fid] != K14_OOV_SENTINEL) {
            uint32_t j;
            for (j = 0u; j < full_vocab_size; ++j) {
                full_to_compact_ws[j] = K14_OOV_SENTINEL;
            }
            return K14_ERR_DUP_TOKEN;
        }
        full_to_compact_ws[fid] = i;
    }

    map->full_vocab_size = full_vocab_size;
    map->common_vocab_size = common_vocab_size;
    map->compact_to_full = compact_to_full;
    map->full_to_compact = full_to_compact_ws;
    map->initialized = K14_MAGIC_VOCAB;
    return K14_OK;
}

k14_status_t k14_vocab_compact_to_full(const k14_vocab_map_t *map,
                                       uint32_t compact_id,
                                       uint32_t *out_full_id) {
    if (map == NULL || out_full_id == NULL) {
        return K14_ERR_NULL;
    }
    if (map->initialized != K14_MAGIC_VOCAB) {
        return K14_ERR_NOT_INIT;
    }
    if (compact_id >= map->common_vocab_size) {
        return K14_ERR_OUT_OF_RANGE;
    }
    *out_full_id = map->compact_to_full[compact_id];
    return K14_OK;
}

k14_status_t k14_vocab_full_to_compact(const k14_vocab_map_t *map,
                                       uint32_t full_id,
                                       uint32_t *out_compact_id) {
    uint32_t cid;
    if (map == NULL || out_compact_id == NULL) {
        return K14_ERR_NULL;
    }
    if (map->initialized != K14_MAGIC_VOCAB) {
        return K14_ERR_NOT_INIT;
    }
    if (full_id >= map->full_vocab_size) {
        return K14_ERR_OUT_OF_RANGE;
    }
    cid = map->full_to_compact[full_id];
    if (cid == K14_OOV_SENTINEL) {
        return K14_ERR_OOV;
    }
    *out_compact_id = cid;
    return K14_OK;
}

k14_status_t k14_vocab_map_batch_to_full(const k14_vocab_map_t *map,
                                         const k14_locale_state_t *locale,
                                         const uint32_t *compact_ids,
                                         uint32_t count,
                                         uint32_t *out_full_ids) {
    uint32_t i;
    if (map == NULL || locale == NULL) {
        return K14_ERR_NULL;
    }
    if (map->initialized != K14_MAGIC_VOCAB ||
        locale->initialized != K14_MAGIC_LOCALE) {
        return K14_ERR_NOT_INIT;
    }
    if (count == 0u) {
        return K14_OK;
    }
    if (compact_ids == NULL || out_full_ids == NULL) {
        return K14_ERR_NULL;
    }
    if (k14_locale_is_common_vocab_enabled(locale) == 0 &&
        map->common_vocab_size < map->full_vocab_size) {
        return K14_ERR_LOCALE_DISABLED;
    }
    for (i = 0u; i < count; ++i) {
        if (compact_ids[i] >= map->common_vocab_size) {
            return K14_ERR_OUT_OF_RANGE;
        }
    }
    for (i = 0u; i < count; ++i) {
        out_full_ids[i] = map->compact_to_full[compact_ids[i]];
    }
    return K14_OK;
}

k14_status_t k14_vocab_filter_logits(const k14_vocab_map_t *map,
                                     const float *full_logits,
                                     uint32_t full_len,
                                     float *out_compact_logits,
                                     uint32_t out_len) {
    uint32_t i;
    if (map == NULL || full_logits == NULL || out_compact_logits == NULL) {
        return K14_ERR_NULL;
    }
    if (map->initialized != K14_MAGIC_VOCAB) {
        return K14_ERR_NOT_INIT;
    }
    if (full_len != map->full_vocab_size || out_len != map->common_vocab_size) {
        return K14_ERR_BAD_LEN;
    }
    /* Validate full_logits non-NaN before writing out_compact_logits */
    for (i = 0u; i < full_len; ++i) {
        if (k14_bits_is_nan(k14_f32_to_bits(full_logits[i]))) {
            return K14_ERR_NAN_LOGIT;
        }
    }
    for (i = 0u; i < out_len; ++i) {
        uint32_t bits = k14_bits_canon_zero(
            k14_f32_to_bits(full_logits[map->compact_to_full[i]]));
        out_compact_logits[i] = k14_bits_to_f32(bits);
    }
    return K14_OK;
}

/* Canonical comparator: higher score wins; ties break by lower full_token_id */
static int k14_cand_better(float score_a, uint32_t fid_a,
                           float score_b, uint32_t fid_b) {
    if (score_a > score_b) {
        return 1;
    }
    if (score_a == score_b && fid_a < fid_b) {
        return 1;
    }
    return 0;
}

k14_status_t k14_mtp_draft_greedy(const k14_vocab_map_t *map,
                                  const k14_locale_state_t *locale,
                                  const float *draft_logits,
                                  uint32_t draft_logits_len,
                                  k14_draft_result_t *out_draft) {
    int use_common;
    uint32_t i;
    uint32_t best_fid = 0u;
    uint32_t best_cid = K14_OOV_SENTINEL;
    float best_score = 0.0f;

    if (map == NULL || locale == NULL || draft_logits == NULL ||
        out_draft == NULL) {
        return K14_ERR_NULL;
    }
    if (map->initialized != K14_MAGIC_VOCAB ||
        locale->initialized != K14_MAGIC_LOCALE) {
        return K14_ERR_NOT_INIT;
    }

    if (draft_logits_len == map->full_vocab_size) {
        use_common = 0;
    } else if (draft_logits_len == map->common_vocab_size) {
        if (k14_locale_is_common_vocab_enabled(locale) == 0) {
            return K14_ERR_LOCALE_DISABLED;
        }
        use_common = 1;
    } else {
        return K14_ERR_BAD_LEN;
    }

    for (i = 0u; i < draft_logits_len; ++i) {
        uint32_t bits = k14_f32_to_bits(draft_logits[i]);
        uint32_t fid;
        float val;
        if (k14_bits_is_nan(bits)) {
            return K14_ERR_NAN_LOGIT;
        }
        val = k14_bits_to_f32(k14_bits_canon_zero(bits));
        fid = use_common ? map->compact_to_full[i] : i;
        if (i == 0u || k14_cand_better(val, fid, best_score, best_fid)) {
            best_score = val;
            best_fid = fid;
            best_cid = use_common ? i : map->full_to_compact[i];
        }
    }

    out_draft->full_token_id = best_fid;
    out_draft->compact_id = best_cid;
    out_draft->score = best_score;
    out_draft->used_common_vocab = use_common ? 1u : 0u;
    out_draft->disable_reason = locale->disable_reason;
    return K14_OK;
}

k14_status_t k14_mtp_draft_topk(const k14_vocab_map_t *map,
                                const k14_locale_state_t *locale,
                                const float *draft_logits,
                                uint32_t draft_logits_len,
                                uint32_t top_k,
                                k14_draft_candidate_t *out_candidates,
                                uint32_t *out_count) {
    int use_common;
    uint32_t keep;
    uint32_t filled = 0u;
    uint32_t i;
    k14_draft_candidate_t local_top[K14_MAX_DRAFT_TOPK];

    if (map == NULL || locale == NULL || draft_logits == NULL ||
        out_candidates == NULL || out_count == NULL) {
        return K14_ERR_NULL;
    }
    if (map->initialized != K14_MAGIC_VOCAB ||
        locale->initialized != K14_MAGIC_LOCALE) {
        return K14_ERR_NOT_INIT;
    }
    if (top_k == 0u || top_k > K14_MAX_DRAFT_TOPK) {
        return K14_ERR_BAD_PARAM;
    }

    if (draft_logits_len == map->full_vocab_size) {
        use_common = 0;
    } else if (draft_logits_len == map->common_vocab_size) {
        if (k14_locale_is_common_vocab_enabled(locale) == 0) {
            return K14_ERR_LOCALE_DISABLED;
        }
        use_common = 1;
    } else {
        return K14_ERR_BAD_LEN;
    }

    keep = (top_k < draft_logits_len) ? top_k : draft_logits_len;

    for (i = 0u; i < draft_logits_len; ++i) {
        uint32_t bits = k14_f32_to_bits(draft_logits[i]);
        uint32_t fid;
        uint32_t cid;
        float val;
        uint32_t pos;

        if (k14_bits_is_nan(bits)) {
            return K14_ERR_NAN_LOGIT;
        }
        val = k14_bits_to_f32(k14_bits_canon_zero(bits));
        fid = use_common ? map->compact_to_full[i] : i;
        cid = use_common ? i : map->full_to_compact[i];

        if (filled == keep &&
            !k14_cand_better(val, fid,
                             local_top[filled - 1u].score,
                             local_top[filled - 1u].full_token_id)) {
            continue;
        }
        pos = (filled < keep) ? filled : (keep - 1u);
        while (pos > 0u &&
               k14_cand_better(val, fid,
                               local_top[pos - 1u].score,
                               local_top[pos - 1u].full_token_id)) {
            local_top[pos] = local_top[pos - 1u];
            pos -= 1u;
        }
        local_top[pos].full_token_id = fid;
        local_top[pos].compact_id = cid;
        local_top[pos].score = val;
        if (filled < keep) {
            filled += 1u;
        }
    }

    for (i = 0u; i < filled; ++i) {
        out_candidates[i] = local_top[i];
    }
    *out_count = filled;
    return K14_OK;
}

k14_status_t k14_verify_greedy_exact(const float *target_full_logits,
                                     uint32_t full_vocab_size,
                                     uint32_t draft_full_token_id,
                                     k14_verify_result_t *out_verify) {
    uint32_t i;
    uint32_t best_fid = 0u;
    float best_score = 0.0f;

    if (target_full_logits == NULL || out_verify == NULL) {
        return K14_ERR_NULL;
    }
    if (full_vocab_size == 0u || full_vocab_size > K14_MAX_FULL_VOCAB) {
        return K14_ERR_BAD_VOCAB;
    }
    if (draft_full_token_id >= full_vocab_size) {
        return K14_ERR_OUT_OF_RANGE;
    }

    for (i = 0u; i < full_vocab_size; ++i) {
        uint32_t bits = k14_f32_to_bits(target_full_logits[i]);
        float val;
        if (k14_bits_is_nan(bits)) {
            return K14_ERR_NAN_LOGIT;
        }
        val = k14_bits_to_f32(k14_bits_canon_zero(bits));
        if (i == 0u || k14_cand_better(val, i, best_score, best_fid)) {
            best_score = val;
            best_fid = i;
        }
    }

    out_verify->accepted_token_id = best_fid;
    out_verify->draft_token_id = draft_full_token_id;
    out_verify->target_score = best_score;
    out_verify->accepted = (draft_full_token_id == best_fid) ? 1u : 0u;
    return K14_OK;
}

k14_status_t k14_verify_reject_step(float p_target_draft,
                                    float q_draft,
                                    float u_clamped,
                                    int *out_accept) {
    uint32_t pb, qb, ub;
    float u_max;

    if (out_accept == NULL) {
        return K14_ERR_NULL;
    }
    pb = k14_f32_to_bits(p_target_draft);
    qb = k14_f32_to_bits(q_draft);
    ub = k14_f32_to_bits(u_clamped);
    if (!k14_bits_is_finite(pb) || !k14_bits_is_finite(qb) ||
        !k14_bits_is_finite(ub)) {
        return K14_ERR_BAD_PARAM;
    }
    u_max = k14_bits_to_f32(K14_BITS_ONE_MINUS_EPS);
    if (p_target_draft < 0.0f || p_target_draft > 1.0f ||
        q_draft < 0.0f || q_draft > 1.0f ||
        u_clamped < 0.0f || u_clamped > u_max) {
        return K14_ERR_BAD_PARAM;
    }
    /* OOV / zero-support draft tokens always reject without division by zero */
    if (q_draft == 0.0f) {
        *out_accept = 0;
        return K14_OK;
    }
    if (p_target_draft >= q_draft) {
        *out_accept = 1;
        return K14_OK;
    }
    *out_accept = (u_clamped < (p_target_draft / q_draft)) ? 1 : 0;
    return K14_OK;
}

/* ---- CoPyro Bounded Suffix Matcher ---- */

k14_copyro_cfg_t k14_copyro_default_cfg(uint32_t vocab_size) {
    k14_copyro_cfg_t cfg;
    cfg.vocab_size = vocab_size;
    cfg.ngram_k = 4u;
    cfg.num_buckets = 1024u;
    cfg.bucket_ways = 4u;
    cfg.max_probes = 16u;
    cfg.max_ctx_cmp = 16u;
    cfg.hash_bits = 64u;
    cfg._pad = 0u;
    cfg.hash_seed = UINT64_C(0xA5A5A5A55A5A5A5A);
    return cfg;
}

static uint64_t k14_copyro_mix_tok(uint32_t tok, uint64_t seed_offset) {
    return (uint64_t)tok + UINT64_C(1) + seed_offset;
}

static uint64_t k14_copyro_hash_slice(const uint32_t *tokens,
                                      uint32_t len,
                                      uint64_t seed_offset) {
    uint64_t h = 0u;
    uint32_t i;
    for (i = 0u; i < len; ++i) {
        h = h * K14_HASH_MULT + k14_copyro_mix_tok(tokens[i], seed_offset);
    }
    return h;
}

static void k14_copyro_clear_state(k14_copyro_t *ctx) {
    uint32_t total_slots = ctx->cfg.num_buckets * ctx->cfg.bucket_ways;
    uint32_t i;
    for (i = 0u; i < total_slots; ++i) {
        ctx->table[i].hash = 0u;
        ctx->table[i].end_pos_plus1 = 0u;
    }
    ctx->rolling_hash = 0u;
    ctx->total_written = 0u;
    ctx->stats.total_written = 0u;
    ctx->stats.indexed_grams = 0u;
    ctx->stats.lookup_calls = 0u;
    ctx->stats.hash_hits = 0u;
    ctx->stats.exact_matches = 0u;
    ctx->stats.collision_rejects = 0u;
    ctx->stats.stale_skips = 0u;
    ctx->stats.probes_used = 0u;
}

k14_status_t k14_copyro_init(k14_copyro_t *ctx,
                             const k14_copyro_cfg_t *cfg,
                             uint32_t *ring_ws,
                             uint32_t ring_cap,
                             k14_copyro_entry_t *table_ws,
                             uint32_t table_entries_cap) {
    uint64_t pow_val = UINT64_C(1);
    uint32_t i;
    uint32_t needed_slots;

    if (ctx == NULL) {
        return K14_ERR_NULL;
    }
    ctx->initialized = 0u;
    ctx->ring_tokens = NULL;
    ctx->table = NULL;

    if (cfg == NULL || ring_ws == NULL || table_ws == NULL) {
        return K14_ERR_NULL;
    }
    if (cfg->vocab_size == 0u || cfg->vocab_size > K14_MAX_FULL_VOCAB) {
        return K14_ERR_BAD_VOCAB;
    }
    if (cfg->ngram_k == 0u || cfg->ngram_k > K14_COPYRO_MAX_K) {
        return K14_ERR_BAD_CFG;
    }
    if (!k14_is_pow2_u32(ring_cap) ||
        ring_cap < K14_COPYRO_MIN_RING ||
        ring_cap > K14_COPYRO_MAX_RING ||
        ring_cap <= cfg->ngram_k) {
        return K14_ERR_BAD_CFG;
    }
    if (!k14_is_pow2_u32(cfg->num_buckets) ||
        cfg->num_buckets < K14_COPYRO_MIN_BUCKETS ||
        cfg->num_buckets > K14_COPYRO_MAX_BUCKETS) {
        return K14_ERR_BAD_CFG;
    }
    if (cfg->bucket_ways == 0u || cfg->bucket_ways > K14_COPYRO_MAX_WAYS) {
        return K14_ERR_BAD_CFG;
    }
    if (cfg->num_buckets > (K14_COPYRO_MAX_TABLE / cfg->bucket_ways)) {
        return K14_ERR_BAD_CFG;
    }
    needed_slots = cfg->num_buckets * cfg->bucket_ways;
    if (table_entries_cap < needed_slots) {
        return K14_ERR_BAD_LEN;
    }
    if (cfg->max_probes == 0u || cfg->max_probes > K14_COPYRO_MAX_PROBES) {
        return K14_ERR_BAD_CFG;
    }
    if (cfg->max_ctx_cmp < cfg->ngram_k ||
        cfg->max_ctx_cmp > K14_COPYRO_MAX_CTX_CMP) {
        return K14_ERR_BAD_CFG;
    }
    if (cfg->hash_bits == 0u || cfg->hash_bits > 64u) {
        return K14_ERR_BAD_CFG;
    }

    for (i = 1u; i < cfg->ngram_k; ++i) {
        pow_val *= K14_HASH_MULT;
    }

    ctx->cfg = *cfg;
    ctx->ring_tokens = ring_ws;
    ctx->table = table_ws;
    ctx->ring_cap = ring_cap;
    ctx->ring_mask = ring_cap - 1u;
    ctx->bucket_mask = cfg->num_buckets - 1u;
    ctx->hash_mask = k14_hash_mask_from_bits(cfg->hash_bits);
    ctx->roll_pow = pow_val;
    ctx->seed_offset = k14_avalanche64(cfg->hash_seed);
    k14_copyro_clear_state(ctx);
    ctx->initialized = K14_MAGIC_COPYRO;
    return K14_OK;
}

k14_status_t k14_copyro_reset(k14_copyro_t *ctx) {
    if (ctx == NULL) {
        return K14_ERR_NULL;
    }
    if (ctx->initialized != K14_MAGIC_COPYRO) {
        return K14_ERR_NOT_INIT;
    }
    k14_copyro_clear_state(ctx);
    return K14_OK;
}

static void k14_copyro_bucket_insert(k14_copyro_t *ctx,
                                     uint64_t masked_hash,
                                     uint64_t end_pos) {
    uint32_t ways = ctx->cfg.bucket_ways;
    uint32_t bucket = (uint32_t)(k14_avalanche64(masked_hash) &
                                 (uint64_t)ctx->bucket_mask);
    size_t base = (size_t)bucket * (size_t)ways;
    uint32_t w;
    uint32_t victim = 0u;
    uint64_t min_pos_plus1 = ctx->table[base].end_pos_plus1;

    /* Replace empty slot first; otherwise evict oldest end_pos_plus1 */
    for (w = 0u; w < ways; ++w) {
        uint64_t ep1 = ctx->table[base + w].end_pos_plus1;
        if (ep1 == 0u) {
            victim = w;
            break;
        }
        if (ep1 < min_pos_plus1) {
            min_pos_plus1 = ep1;
            victim = w;
        }
    }
    ctx->table[base + victim].hash = masked_hash;
    ctx->table[base + victim].end_pos_plus1 = end_pos + UINT64_C(1);
    ctx->stats.indexed_grams += 1u;
}

k14_status_t k14_copyro_push_tokens(k14_copyro_t *ctx,
                                    const uint32_t *tokens,
                                    uint32_t count) {
    uint32_t i;
    uint64_t k;

    if (ctx == NULL) {
        return K14_ERR_NULL;
    }
    if (ctx->initialized != K14_MAGIC_COPYRO) {
        return K14_ERR_NOT_INIT;
    }
    if (count == 0u) {
        return K14_OK;
    }
    if (tokens == NULL) {
        return K14_ERR_NULL;
    }
    if (ctx->total_written > UINT64_C(0xFFFFFFFFFFFFFFFE) - (uint64_t)count) {
        return K14_ERR_OVERFLOW;
    }
    /* Validate full input slice before mutating ring or hash table */
    for (i = 0u; i < count; ++i) {
        if (tokens[i] >= ctx->cfg.vocab_size) {
            return K14_ERR_OUT_OF_RANGE;
        }
    }

    k = (uint64_t)ctx->cfg.ngram_k;
    for (i = 0u; i < count; ++i) {
        uint64_t pos = ctx->total_written;
        uint32_t tok = tokens[i];
        uint64_t h = ctx->rolling_hash;

        if (pos >= k) {
            uint32_t old_tok = ctx->ring_tokens[(uint32_t)((pos - k) &
                                                (uint64_t)ctx->ring_mask)];
            h -= k14_copyro_mix_tok(old_tok, ctx->seed_offset) * ctx->roll_pow;
        }
        h = h * K14_HASH_MULT + k14_copyro_mix_tok(tok, ctx->seed_offset);
        ctx->rolling_hash = h;

        ctx->ring_tokens[(uint32_t)(pos & (uint64_t)ctx->ring_mask)] = tok;
        ctx->total_written = pos + UINT64_C(1);

        if (ctx->total_written >= k) {
            k14_copyro_bucket_insert(ctx, h & ctx->hash_mask, pos);
        }
    }
    ctx->stats.total_written = ctx->total_written;
    return K14_OK;
}

k14_status_t k14_copyro_push_token(k14_copyro_t *ctx, uint32_t token) {
    return k14_copyro_push_tokens(ctx, &token, 1u);
}

k14_status_t k14_copyro_propose(k14_copyro_t *ctx,
                                const uint32_t *query_tail,
                                uint32_t query_len,
                                uint32_t max_draft_len,
                                k14_copyro_proposal_t *out_prop) {
    uint32_t k;
    uint32_t ways;
    uint32_t bucket;
    uint32_t w;
    uint32_t i;
    uint64_t masked_q;
    uint64_t valid_start;
    uint32_t probes = 0u;
    uint32_t col_rejects = 0u;
    uint32_t stale_skips = 0u;
    uint32_t hits = 0u;
    int found = 0;
    uint32_t best_ctx_len = 0u;
    uint64_t best_end_pos = 0u;
    uint32_t max_cmp;
    size_t base;

    if (ctx == NULL || query_tail == NULL || out_prop == NULL) {
        return K14_ERR_NULL;
    }
    if (ctx->initialized != K14_MAGIC_COPYRO) {
        return K14_ERR_NOT_INIT;
    }
    k = ctx->cfg.ngram_k;
    if (query_len < k) {
        return K14_ERR_BAD_LEN;
    }
    if (max_draft_len == 0u || max_draft_len > K14_COPYRO_MAX_DRAFT) {
        return K14_ERR_BAD_PARAM;
    }
    for (i = 0u; i < query_len; ++i) {
        if (query_tail[i] >= ctx->cfg.vocab_size) {
            return K14_ERR_OUT_OF_RANGE;
        }
    }

    masked_q = k14_copyro_hash_slice(query_tail + (query_len - k),
                                     k, ctx->seed_offset) & ctx->hash_mask;
    ways = ctx->cfg.bucket_ways;
    bucket = (uint32_t)(k14_avalanche64(masked_q) & (uint64_t)ctx->bucket_mask);
    base = (size_t)bucket * (size_t)ways;
    valid_start = (ctx->total_written > (uint64_t)ctx->ring_cap)
                      ? (ctx->total_written - (uint64_t)ctx->ring_cap)
                      : UINT64_C(0);
    max_cmp = (query_len < ctx->cfg.max_ctx_cmp)
                  ? query_len
                  : ctx->cfg.max_ctx_cmp;

    for (w = 0u; w < ways && probes < ctx->cfg.max_probes; ++w) {
        uint64_t ep1 = ctx->table[base + w].end_pos_plus1;
        uint64_t ehash = ctx->table[base + w].hash;
        uint64_t end_pos;
        uint64_t gram_start;
        uint32_t j;
        int match = 1;
        uint32_t matched_len;

        probes += 1u;
        if (ep1 == 0u) {
            continue;
        }
        if (ehash != masked_q) {
            continue;
        }
        hits += 1u;
        end_pos = ep1 - UINT64_C(1);
        if (end_pos < (uint64_t)(k - 1u)) {
            stale_skips += 1u;
            continue;
        }
        gram_start = end_pos - (uint64_t)(k - 1u);
        if (gram_start < valid_start) {
            stale_skips += 1u;
            continue;
        }
        /* Need at least 1 continuation token strictly after end_pos */
        if (end_pos + UINT64_C(1) >= ctx->total_written) {
            continue;
        }
        /* Mandatory exact k-gram token compare (never trust hash alone!) */
        for (j = 0u; j < k; ++j) {
            uint32_t rt = ctx->ring_tokens[(uint32_t)((gram_start + (uint64_t)j) &
                                           (uint64_t)ctx->ring_mask)];
            if (rt != query_tail[query_len - k + j]) {
                match = 0;
                break;
            }
        }
        if (!match) {
            col_rejects += 1u;
            continue;
        }
        /* Bounded backward extension for best-suffix preference */
        matched_len = k;
        while (matched_len < max_cmp) {
            uint64_t back = (uint64_t)(matched_len - k + 1u);
            uint32_t rt;
            if (gram_start < valid_start + back) {
                break;
            }
            rt = ctx->ring_tokens[(uint32_t)((gram_start - back) &
                                  (uint64_t)ctx->ring_mask)];
            if (rt != query_tail[query_len - matched_len - 1u]) {
                break;
            }
            matched_len += 1u;
        }
        if (!found ||
            matched_len > best_ctx_len ||
            (matched_len == best_ctx_len && end_pos > best_end_pos)) {
            found = 1;
            best_ctx_len = matched_len;
            best_end_pos = end_pos;
        }
    }

    ctx->stats.lookup_calls += 1u;
    ctx->stats.probes_used += (uint64_t)probes;
    ctx->stats.hash_hits += (uint64_t)hits;
    ctx->stats.collision_rejects += (uint64_t)col_rejects;
    ctx->stats.stale_skips += (uint64_t)stale_skips;

    for (i = 0u; i < K14_COPYRO_MAX_DRAFT; ++i) {
        out_prop->tokens[i] = 0u;
    }
    out_prop->probes_used = probes;
    out_prop->collision_rejects = col_rejects;
    out_prop->stale_skips = stale_skips;

    if (!found) {
        out_prop->count = 0u;
        out_prop->matched_ctx_len = 0u;
        out_prop->node_flags = 0u;
        out_prop->match_end_pos = 0u;
        return K14_OK;
    }

    {
        uint64_t cont_start = best_end_pos + UINT64_C(1);
        uint64_t avail = ctx->total_written - cont_start;
        uint32_t out_n = (avail < (uint64_t)max_draft_len)
                             ? (uint32_t)avail
                             : max_draft_len;
        for (i = 0u; i < out_n; ++i) {
            out_prop->tokens[i] =
                ctx->ring_tokens[(uint32_t)((cont_start + (uint64_t)i) &
                                 (uint64_t)ctx->ring_mask)];
        }
        out_prop->count = out_n;
        out_prop->matched_ctx_len = best_ctx_len;
        out_prop->node_flags = K14_NODE_FLAG_COPY_SUFFIX;
        out_prop->match_end_pos = best_end_pos;
        ctx->stats.exact_matches += 1u;
    }
    return K14_OK;
}

k14_status_t k14_copyro_attach_dmtp(const k14_copyro_proposal_t *prop,
                                    int has_t1,
                                    uint32_t t1_token,
                                    k14_copyro_dmtp_branch_t *out_branch) {
    uint32_t i;
    if (prop == NULL || out_branch == NULL) {
        return K14_ERR_NULL;
    }
    if (prop->count > K14_COPYRO_MAX_DRAFT) {
        return K14_ERR_BAD_PARAM;
    }
    for (i = 0u; i < K14_COPYRO_MAX_DRAFT; ++i) {
        out_branch->tokens[i] = 0u;
    }
    if (prop->count == 0u) {
        out_branch->count = 0u;
        out_branch->parent_is_t1 = 0u;
        out_branch->start_depth = 0u;
        out_branch->node_flags = 0u;
        return K14_OK;
    }
    if (has_t1 != 0 && prop->tokens[0] == t1_token) {
        uint32_t rem = prop->count - 1u;
        for (i = 0u; i < rem; ++i) {
            out_branch->tokens[i] = prop->tokens[i + 1u];
        }
        out_branch->count = rem;
        out_branch->parent_is_t1 = (rem > 0u) ? 1u : 0u;
        out_branch->start_depth = (rem > 0u) ? 2u : 0u;
        out_branch->node_flags = (rem > 0u) ? K14_NODE_FLAG_COPY_SUFFIX : 0u;
    } else {
        for (i = 0u; i < prop->count; ++i) {
            out_branch->tokens[i] = prop->tokens[i];
        }
        out_branch->count = prop->count;
        out_branch->parent_is_t1 = 0u;
        out_branch->start_depth = 1u;
        out_branch->node_flags = K14_NODE_FLAG_COPY_SUFFIX;
    }
    return K14_OK;
}

k14_status_t k14_copyro_get_stats(const k14_copyro_t *ctx,
                                  k14_copyro_stats_t *out_stats) {
    if (ctx == NULL || out_stats == NULL) {
        return K14_ERR_NULL;
    }
    if (ctx->initialized != K14_MAGIC_COPYRO) {
        return K14_ERR_NOT_INIT;
    }
    *out_stats = ctx->stats;
    return K14_OK;
}
