/*
 * SPDX-License-Identifier: MIT-0
 *
 * k10_gpu_sampler.c — Pure ISO C99, zero-heap, zero-libm reference oracle for
 * K10: Zero-D2H GPU Grammar Bitmask + Sparse Penalties + Deterministic Top-64
 * 516 B Little-Endian D2H Readback Packet.
 */

#include "k10_gpu_sampler.h"

#include <limits.h>

/* ---- ISO C99 Compile-Time Layout Assertions ---- */
#define K10S_STATIC_ASSERT(cond, name) \
    typedef char k10s_sa_##name[(cond) ? 1 : -1]

K10S_STATIC_ASSERT(CHAR_BIT == 8, char_bit_is_8);
K10S_STATIC_ASSERT(sizeof(float) == 4u, float_is_32bit);
K10S_STATIC_ASSERT(sizeof(uint32_t) == 4u, uint32_is_32bit);
K10S_STATIC_ASSERT(K10S_MAX_BITMASK_BYTES * 8u == K10S_MAX_VOCAB, bitmask_covers_max_vocab);
K10S_STATIC_ASSERT(K10S_PKT_OFF_LOGITS == K10S_TOP_K * 4u, pkt_logits_offset);
K10S_STATIC_ASSERT(K10S_PKT_OFF_META == K10S_TOP_K * 8u, pkt_meta_offset);
K10S_STATIC_ASSERT(K10S_PACKET_BYTES == K10S_PKT_OFF_META + 4u, pkt_total_516);
K10S_STATIC_ASSERT(K10S_PACKET_BYTES == 516u, pkt_exact_516);

/* ---- Strict-Aliasing-Safe Binary32 Helpers (no <string.h>, no <math.h>) ---- */

static uint32_t k10s_f32_to_bits(float v) {
    uint32_t u = 0u;
    unsigned char *dst = (unsigned char *)&u;
    const unsigned char *src = (const unsigned char *)&v;
    dst[0] = src[0];
    dst[1] = src[1];
    dst[2] = src[2];
    dst[3] = src[3];
    return u;
}

static float k10s_bits_to_f32(uint32_t u) {
    float v = 0.0f;
    unsigned char *dst = (unsigned char *)&v;
    const unsigned char *src = (const unsigned char *)&u;
    dst[0] = src[0];
    dst[1] = src[1];
    dst[2] = src[2];
    dst[3] = src[3];
    return v;
}

static int k10s_bits_is_nan(uint32_t u) {
    return (u & 0x7FFFFFFFu) > K10S_BITS_POS_INF;
}

static int k10s_bits_is_finite(uint32_t u) {
    return (u & 0x7FFFFFFFu) < K10S_BITS_POS_INF;
}

static uint32_t k10s_bits_canon_zero(uint32_t u) {
    return (u == K10S_BITS_NEG_ZERO) ? K10S_BITS_POS_ZERO : u;
}

/* Strictly monotonic total-order key for canonicalized non-NaN binary32 bits.
 * Order: -Inf (0x007FFFFF) < -FLT_MAX < ... < +0.0 (0x80000000) < ... < +Inf (0xFF800000).
 */
static uint32_t k10s_bits_to_sort_key(uint32_t canon_bits) {
    if ((canon_bits & 0x80000000u) != 0u) {
        return ~canon_bits;
    }
    return canon_bits | 0x80000000u;
}

static int k10s_cand_better(uint32_t key_a, uint32_t tok_a,
                            uint32_t key_b, uint32_t tok_b) {
    if (key_a != key_b) {
        return key_a > key_b;
    }
    return tok_a < tok_b;
}

static void k10s_store_le32(uint8_t *dst, uint32_t v) {
    dst[0] = (uint8_t)(v & 0xFFu);
    dst[1] = (uint8_t)((v >> 8) & 0xFFu);
    dst[2] = (uint8_t)((v >> 16) & 0xFFu);
    dst[3] = (uint8_t)((v >> 24) & 0xFFu);
}

static uint32_t k10s_load_le32(const uint8_t *src) {
    return ((uint32_t)src[0])
         | ((uint32_t)src[1] << 8)
         | ((uint32_t)src[2] << 16)
         | ((uint32_t)src[3] << 24);
}

static uint32_t k10s_popcount8(uint8_t b) {
    static const uint8_t k10s_nibble_pop[16] = {
        0u, 1u, 1u, 2u, 1u, 2u, 2u, 3u,
        1u, 2u, 2u, 3u, 2u, 3u, 3u, 4u
    };
    return (uint32_t)k10s_nibble_pop[b & 0x0Fu]
         + (uint32_t)k10s_nibble_pop[(b >> 4) & 0x0Fu];
}

static int k10s_bit_allowed(const uint8_t *bitmask, uint32_t tok) {
    return (int)((bitmask[tok >> 3] >> (tok & 7u)) & 1u);
}

/* ---- Shared Validation Helpers ---- */

static k10s_status_t k10s_validate_params(const k10s_params_t *params) {
    uint32_t rep_bits;
    uint32_t freq_bits;
    uint32_t pres_bits;

    if (params == NULL) {
        return K10S_ERR_NULL;
    }

    rep_bits = k10s_f32_to_bits(params->rep_penalty);
    freq_bits = k10s_f32_to_bits(params->freq_penalty);
    pres_bits = k10s_f32_to_bits(params->presence_penalty);

    if (!k10s_bits_is_finite(rep_bits) || !(params->rep_penalty > 0.0f)) {
        return K10S_ERR_BAD_PENALTY;
    }
    if (!k10s_bits_is_finite(freq_bits) || !k10s_bits_is_finite(pres_bits)) {
        return K10S_ERR_BAD_PENALTY;
    }
    return K10S_OK;
}

static k10s_status_t k10s_validate_bitmask(uint32_t vocab_size,
                                           const uint8_t *bitmask,
                                           size_t bitmask_bytes,
                                           int required,
                                           uint32_t *out_allowed_count) {
    size_t req_bytes;
    size_t full_bytes;
    uint32_t rem_bits;
    uint32_t allowed = 0u;
    size_t i;

    if (bitmask == NULL) {
        if (required || bitmask_bytes != 0u) {
            return K10S_ERR_NULL;
        }
        if (out_allowed_count != NULL) {
            *out_allowed_count = vocab_size;
        }
        return K10S_OK;
    }

    req_bytes = k10s_bitmask_bytes(vocab_size);
    if (req_bytes == 0u) {
        return K10S_ERR_BAD_VOCAB;
    }
    if (bitmask_bytes < req_bytes || bitmask_bytes > K10S_MAX_BITMASK_BYTES) {
        return K10S_ERR_BITMASK_LEN;
    }

    full_bytes = (size_t)vocab_size >> 3;
    rem_bits = vocab_size & 7u;

    for (i = 0u; i < full_bytes; ++i) {
        allowed += k10s_popcount8(bitmask[i]);
    }
    if (rem_bits != 0u) {
        uint8_t tail_mask = (uint8_t)((1u << rem_bits) - 1u);
        allowed += k10s_popcount8((uint8_t)(bitmask[full_bytes] & tail_mask));
    }

    if (allowed == 0u) {
        return K10S_ERR_EMPTY_MASK;
    }
    if (out_allowed_count != NULL) {
        *out_allowed_count = allowed;
    }
    return K10S_OK;
}

static k10s_status_t k10s_transform_allowed_bits(uint32_t raw_bits,
                                                 const k10s_sparse_entry_t *entry,
                                                 const k10s_params_t *params,
                                                 uint32_t *out_bits) {
    float x = k10s_bits_to_f32(raw_bits);
    uint32_t res_bits;

    if (entry != NULL) {
        if ((entry->flags & K10S_SPARSE_F_REPEAT) != 0u &&
            entry->count > 0u &&
            params->rep_penalty != 1.0f) {
            x = (x > 0.0f) ? (x / params->rep_penalty) : (x * params->rep_penalty);
        }
        if ((entry->flags & K10S_SPARSE_F_FREQ) != 0u &&
            entry->count > 0u &&
            params->freq_penalty != 0.0f) {
            float freq_term = (float)entry->count * params->freq_penalty;
            x = x - freq_term;
        }
        if ((entry->flags & K10S_SPARSE_F_PRES) != 0u &&
            entry->count > 0u &&
            params->presence_penalty != 0.0f) {
            x = x - params->presence_penalty;
        }
        if ((entry->flags & K10S_SPARSE_F_BIAS) != 0u) {
            x = x + entry->bias;
        }
    }

    res_bits = k10s_f32_to_bits(x);
    if (k10s_bits_is_nan(res_bits)) {
        return K10S_ERR_NAN_LOGIT;
    }
    *out_bits = k10s_bits_canon_zero(res_bits);
    return K10S_OK;
}

/* ---- Public API Implementation ---- */

k10s_params_t k10s_default_params(void) {
    k10s_params_t p;
    p.rep_penalty = 1.0f;
    p.freq_penalty = 0.0f;
    p.presence_penalty = 0.0f;
    return p;
}

size_t k10s_bitmask_bytes(uint32_t vocab_size) {
    if (vocab_size == 0u || vocab_size > K10S_MAX_VOCAB) {
        return 0u;
    }
    return ((size_t)vocab_size + 7u) >> 3;
}

const char *k10s_status_str(k10s_status_t st) {
    switch (st) {
        case K10S_OK:                  return "ok";
        case K10S_ERR_NULL:            return "null pointer";
        case K10S_ERR_BAD_VOCAB:       return "vocab_size out of range (1..262144)";
        case K10S_ERR_BITMASK_LEN:     return "bitmask length truncated or exceeds 32768 bytes";
        case K10S_ERR_EMPTY_MASK:      return "empty/all-zero grammar bitmask";
        case K10S_ERR_BUF_TOO_SMALL:   return "buffer too small";
        case K10S_ERR_SPARSE_OVERFLOW: return "n_sparse exceeds 4096";
        case K10S_ERR_SPARSE_ORDER:    return "sparse token_id unsorted or duplicate";
        case K10S_ERR_SPARSE_OOB:      return "sparse token_id >= vocab_size";
        case K10S_ERR_BAD_FLAGS:       return "unknown sparse flags bit";
        case K10S_ERR_BAD_PENALTY:     return "invalid penalty or non-finite bias";
        case K10S_ERR_NAN_LOGIT:       return "NaN logit encountered";
        case K10S_ERR_BAD_PACKET:      return "invalid 516 B packet";
        default:                       return "unknown status";
    }
}

k10s_status_t k10s_validate_sparse(uint32_t vocab_size,
                                   const k10s_sparse_entry_t *sparse,
                                   size_t n_sparse,
                                   const k10s_params_t *params) {
    k10s_status_t st;
    size_t i;

    if (vocab_size == 0u || vocab_size > K10S_MAX_VOCAB) {
        return K10S_ERR_BAD_VOCAB;
    }

    st = k10s_validate_params(params);
    if (st != K10S_OK) {
        return st;
    }

    if (n_sparse > K10S_MAX_SPARSE) {
        return K10S_ERR_SPARSE_OVERFLOW;
    }
    if (n_sparse > 0u && sparse == NULL) {
        return K10S_ERR_NULL;
    }

    for (i = 0u; i < n_sparse; ++i) {
        uint32_t tok = sparse[i].token_id;
        uint32_t bias_bits = k10s_f32_to_bits(sparse[i].bias);

        if (tok >= vocab_size) {
            return K10S_ERR_SPARSE_OOB;
        }
        if (i > 0u && tok <= sparse[i - 1u].token_id) {
            return K10S_ERR_SPARSE_ORDER;
        }
        if ((sparse[i].flags & ~K10S_SPARSE_F_MASK) != 0u) {
            return K10S_ERR_BAD_FLAGS;
        }
        if (!k10s_bits_is_finite(bias_bits)) {
            return K10S_ERR_BAD_PENALTY;
        }
    }

    return K10S_OK;
}

k10s_status_t k10s_logit_bitmask_f32(const float *logits_in,
                                     size_t logits_count,
                                     float *logits_out,
                                     size_t out_count,
                                     uint32_t vocab_size,
                                     const uint8_t *bitmask,
                                     size_t bitmask_bytes,
                                     uint32_t *out_allowed_count) {
    k10s_status_t st;
    uint32_t allowed = 0u;
    uint32_t tok;

    if (logits_in == NULL || logits_out == NULL || bitmask == NULL) {
        return K10S_ERR_NULL;
    }
    if (vocab_size == 0u || vocab_size > K10S_MAX_VOCAB) {
        return K10S_ERR_BAD_VOCAB;
    }
    if (logits_count < (size_t)vocab_size || out_count < (size_t)vocab_size) {
        return K10S_ERR_BUF_TOO_SMALL;
    }

    st = k10s_validate_bitmask(vocab_size, bitmask, bitmask_bytes, 1, &allowed);
    if (st != K10S_OK) {
        return st;
    }

    /* Validate all raw logits before mutating logits_out (atomic fail-closed). */
    for (tok = 0u; tok < vocab_size; ++tok) {
        uint32_t raw_bits = k10s_f32_to_bits(logits_in[tok]);
        if (k10s_bits_is_nan(raw_bits)) {
            return K10S_ERR_NAN_LOGIT;
        }
    }

    for (tok = 0u; tok < vocab_size; ++tok) {
        if (k10s_bit_allowed(bitmask, tok)) {
            logits_out[tok] = logits_in[tok];
        } else {
            logits_out[tok] = k10s_bits_to_f32(K10S_BITS_NEG_INF);
        }
    }

    if (out_allowed_count != NULL) {
        *out_allowed_count = allowed;
    }
    return K10S_OK;
}

k10s_status_t k10s_apply_sparse_penalties_f32(const float *logits_in,
                                              size_t logits_count,
                                              float *logits_out,
                                              size_t out_count,
                                              uint32_t vocab_size,
                                              const uint8_t *bitmask,
                                              size_t bitmask_bytes,
                                              const k10s_sparse_entry_t *sparse,
                                              size_t n_sparse,
                                              const k10s_params_t *params) {
    k10s_status_t st;
    size_t sp_idx;
    uint32_t tok;

    if (logits_in == NULL || logits_out == NULL || params == NULL) {
        return K10S_ERR_NULL;
    }
    if (vocab_size == 0u || vocab_size > K10S_MAX_VOCAB) {
        return K10S_ERR_BAD_VOCAB;
    }
    if (logits_count < (size_t)vocab_size || out_count < (size_t)vocab_size) {
        return K10S_ERR_BUF_TOO_SMALL;
    }

    st = k10s_validate_sparse(vocab_size, sparse, n_sparse, params);
    if (st != K10S_OK) {
        return st;
    }

    st = k10s_validate_bitmask(vocab_size, bitmask, bitmask_bytes, 0, NULL);
    if (st != K10S_OK) {
        return st;
    }

    /* Pass 1: verify no raw or post-transform NaN before touching logits_out. */
    sp_idx = 0u;
    for (tok = 0u; tok < vocab_size; ++tok) {
        uint32_t raw_bits = k10s_f32_to_bits(logits_in[tok]);
        const k10s_sparse_entry_t *entry = NULL;

        if (k10s_bits_is_nan(raw_bits)) {
            return K10S_ERR_NAN_LOGIT;
        }
        if (sp_idx < n_sparse && sparse[sp_idx].token_id == tok) {
            entry = &sparse[sp_idx];
            sp_idx++;
        }
        if (bitmask == NULL || k10s_bit_allowed(bitmask, tok)) {
            uint32_t dummy_bits = 0u;
            st = k10s_transform_allowed_bits(raw_bits, entry, params, &dummy_bits);
            if (st != K10S_OK) {
                return st;
            }
        }
    }

    /* Pass 2: commit transformed logits. */
    sp_idx = 0u;
    for (tok = 0u; tok < vocab_size; ++tok) {
        uint32_t raw_bits = k10s_f32_to_bits(logits_in[tok]);
        const k10s_sparse_entry_t *entry = NULL;

        if (sp_idx < n_sparse && sparse[sp_idx].token_id == tok) {
            entry = &sparse[sp_idx];
            sp_idx++;
        }
        if (bitmask != NULL && !k10s_bit_allowed(bitmask, tok)) {
            logits_out[tok] = k10s_bits_to_f32(K10S_BITS_NEG_INF);
        } else {
            uint32_t out_bits = 0u;
            (void)k10s_transform_allowed_bits(raw_bits, entry, params, &out_bits);
            logits_out[tok] = k10s_bits_to_f32(out_bits);
        }
    }

    return K10S_OK;
}

k10s_status_t k10s_sample_top64_packet(const float *logits,
                                       size_t logits_count,
                                       uint32_t vocab_size,
                                       const uint8_t *bitmask,
                                       size_t bitmask_bytes,
                                       const k10s_sparse_entry_t *sparse,
                                       size_t n_sparse,
                                       const k10s_params_t *params,
                                       uint8_t *out_packet,
                                       size_t out_packet_bytes) {
    uint32_t top_tok[K10S_TOP_K];
    uint32_t top_key[K10S_TOP_K];
    uint32_t top_bits[K10S_TOP_K];
    uint32_t top_count = 0u;
    uint32_t allowed_count = 0u;
    uint32_t meta_flags = 0u;
    uint32_t meta_word;
    size_t sp_idx = 0u;
    uint32_t tok;
    uint32_t i;
    k10s_status_t st;

    if (logits == NULL || params == NULL || out_packet == NULL) {
        return K10S_ERR_NULL;
    }
    if (vocab_size == 0u || vocab_size > K10S_MAX_VOCAB) {
        return K10S_ERR_BAD_VOCAB;
    }
    if (logits_count < (size_t)vocab_size || out_packet_bytes < K10S_PACKET_BYTES) {
        return K10S_ERR_BUF_TOO_SMALL;
    }

    st = k10s_validate_sparse(vocab_size, sparse, n_sparse, params);
    if (st != K10S_OK) {
        return st;
    }

    st = k10s_validate_bitmask(vocab_size, bitmask, bitmask_bytes, 0, &allowed_count);
    if (st != K10S_OK) {
        return st;
    }

    if (bitmask != NULL) {
        meta_flags |= K10S_META_FLAG_MASK_ENABLED;
    }
    if (n_sparse > 0u) {
        meta_flags |= K10S_META_FLAG_SPARSE_APPLIED;
    }

    for (i = 0u; i < K10S_TOP_K; ++i) {
        top_tok[i] = K10S_TOKEN_PAD;
        top_key[i] = 0u;
        top_bits[i] = K10S_BITS_NEG_INF;
    }

    for (tok = 0u; tok < vocab_size; ++tok) {
        uint32_t raw_bits = k10s_f32_to_bits(logits[tok]);
        const k10s_sparse_entry_t *entry = NULL;
        uint32_t val_bits = 0u;
        uint32_t key;

        if (k10s_bits_is_nan(raw_bits)) {
            return K10S_ERR_NAN_LOGIT;
        }
        if (sp_idx < n_sparse && sparse[sp_idx].token_id == tok) {
            entry = &sparse[sp_idx];
            sp_idx++;
        }
        if (bitmask != NULL && !k10s_bit_allowed(bitmask, tok)) {
            continue;
        }

        st = k10s_transform_allowed_bits(raw_bits, entry, params, &val_bits);
        if (st != K10S_OK) {
            return st;
        }

        if (val_bits == K10S_BITS_POS_INF) {
            meta_flags |= K10S_META_FLAG_POS_INF_SEEN;
        } else if (val_bits == K10S_BITS_NEG_INF) {
            meta_flags |= K10S_META_FLAG_NEG_INF_ALLOW;
        }

        key = k10s_bits_to_sort_key(val_bits);
        if (top_count < K10S_TOP_K) {
            uint32_t pos = top_count;
            while (pos > 0u && k10s_cand_better(key, tok, top_key[pos - 1u], top_tok[pos - 1u])) {
                top_key[pos] = top_key[pos - 1u];
                top_tok[pos] = top_tok[pos - 1u];
                top_bits[pos] = top_bits[pos - 1u];
                pos--;
            }
            top_key[pos] = key;
            top_tok[pos] = tok;
            top_bits[pos] = val_bits;
            top_count++;
        } else if (k10s_cand_better(key, tok, top_key[K10S_TOP_K - 1u], top_tok[K10S_TOP_K - 1u])) {
            uint32_t pos = K10S_TOP_K - 1u;
            while (pos > 0u && k10s_cand_better(key, tok, top_key[pos - 1u], top_tok[pos - 1u])) {
                top_key[pos] = top_key[pos - 1u];
                top_tok[pos] = top_tok[pos - 1u];
                top_bits[pos] = top_bits[pos - 1u];
                pos--;
            }
            top_key[pos] = key;
            top_tok[pos] = tok;
            top_bits[pos] = val_bits;
        }
    }

    if (top_count == 0u) {
        return K10S_ERR_EMPTY_MASK;
    }
    if (allowed_count > K10S_TOP_K) {
        meta_flags |= K10S_META_FLAG_TRUNCATED;
    }
    if (top_count < K10S_TOP_K) {
        meta_flags |= K10S_META_FLAG_PADDED;
    }

    meta_word = (top_count & 0xFFu)
              | ((meta_flags & 0xFFu) << 8)
              | ((K10S_PACKET_VERSION & 0xFFu) << 16);

    /* Commit exact 516 B little-endian SoA packet only after full validation. */
    for (i = 0u; i < K10S_TOP_K; ++i) {
        k10s_store_le32(out_packet + K10S_PKT_OFF_TOKENS + ((size_t)i * 4u), top_tok[i]);
        k10s_store_le32(out_packet + K10S_PKT_OFF_LOGITS + ((size_t)i * 4u), top_bits[i]);
    }
    k10s_store_le32(out_packet + K10S_PKT_OFF_META, meta_word);

    return K10S_OK;
}

k10s_status_t k10s_decode_packet_le(const uint8_t *packet,
                                    size_t packet_bytes,
                                    k10s_packet_t *out_decoded) {
    k10s_packet_t tmp;
    uint32_t reserved;
    uint32_t prev_key = 0u;
    uint32_t prev_tok = 0u;
    uint32_t i;

    if (packet == NULL || out_decoded == NULL) {
        return K10S_ERR_NULL;
    }
    if (packet_bytes < K10S_PACKET_BYTES) {
        return K10S_ERR_BUF_TOO_SMALL;
    }

    tmp.meta = k10s_load_le32(packet + K10S_PKT_OFF_META);
    tmp.valid_count = tmp.meta & 0xFFu;
    tmp.flags = (tmp.meta >> 8) & 0xFFu;
    tmp.version = (tmp.meta >> 16) & 0xFFu;
    reserved = (tmp.meta >> 24) & 0xFFu;

    if (tmp.version != K10S_PACKET_VERSION || reserved != 0u) {
        return K10S_ERR_BAD_PACKET;
    }
    if ((tmp.flags & ~K10S_META_FLAG_ALL) != 0u) {
        return K10S_ERR_BAD_PACKET;
    }
    if (tmp.valid_count == 0u || tmp.valid_count > K10S_TOP_K) {
        return K10S_ERR_BAD_PACKET;
    }
    if (tmp.valid_count < K10S_TOP_K) {
        if ((tmp.flags & K10S_META_FLAG_PADDED) == 0u ||
            (tmp.flags & K10S_META_FLAG_TRUNCATED) != 0u) {
            return K10S_ERR_BAD_PACKET;
        }
    } else if ((tmp.flags & K10S_META_FLAG_PADDED) != 0u) {
        return K10S_ERR_BAD_PACKET;
    }

    for (i = 0u; i < K10S_TOP_K; ++i) {
        tmp.token_ids[i] = k10s_load_le32(packet + K10S_PKT_OFF_TOKENS + ((size_t)i * 4u));
        tmp.logit_bits[i] = k10s_load_le32(packet + K10S_PKT_OFF_LOGITS + ((size_t)i * 4u));
    }

    for (i = 0u; i < tmp.valid_count; ++i) {
        uint32_t tok = tmp.token_ids[i];
        uint32_t lb = tmp.logit_bits[i];
        uint32_t key;

        if (tok >= K10S_MAX_VOCAB) {
            return K10S_ERR_BAD_PACKET;
        }
        if (k10s_bits_is_nan(lb) || lb == K10S_BITS_NEG_ZERO) {
            return K10S_ERR_BAD_PACKET;
        }
        if (lb == K10S_BITS_POS_INF && (tmp.flags & K10S_META_FLAG_POS_INF_SEEN) == 0u) {
            return K10S_ERR_BAD_PACKET;
        }
        if (lb == K10S_BITS_NEG_INF && (tmp.flags & K10S_META_FLAG_NEG_INF_ALLOW) == 0u) {
            return K10S_ERR_BAD_PACKET;
        }

        key = k10s_bits_to_sort_key(lb);
        if (i > 0u && !k10s_cand_better(prev_key, prev_tok, key, tok)) {
            return K10S_ERR_BAD_PACKET;
        }
        prev_key = key;
        prev_tok = tok;
    }

    for (i = tmp.valid_count; i < K10S_TOP_K; ++i) {
        if (tmp.token_ids[i] != K10S_TOKEN_PAD || tmp.logit_bits[i] != K10S_BITS_NEG_INF) {
            return K10S_ERR_BAD_PACKET;
        }
    }

    for (i = 0u; i < K10S_TOP_K; ++i) {
        out_decoded->token_ids[i] = tmp.token_ids[i];
        out_decoded->logit_bits[i] = tmp.logit_bits[i];
    }
    out_decoded->meta = tmp.meta;
    out_decoded->valid_count = tmp.valid_count;
    out_decoded->flags = tmp.flags;
    out_decoded->version = tmp.version;

    return K10S_OK;
}
