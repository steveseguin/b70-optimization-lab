/*
 * SPDX-License-Identifier: MIT-0
 *
 * k14_vocab_copyro.h — Pure freestanding ISO C99, zero-heap, zero-libm
 * reference kit for BACKLOG ticket K14:
 *   1. Common-Vocab MTP Drafting Filter & Mapper (MTP_VOCAB up to 65536,
 *      full vocab up to 262144) with deterministic locale/script safety
 *      auto-disable (CJK, Hangul, Kana, Arabic, Cyrillic, Indic, high
 *      non-ASCII density, invalid UTF-8, consecutive/rate OOV misses) and
 *      exact full-vocab verification contract (ndiff = 0).
 *   2. CoPyro Bounded Suffix Matcher (caller-supplied workspace, zero malloc)
 *      using an O(1) polynomial rolling hash mod 2^64 + SplitMix64 bucket
 *      avalanche over a monotonic token ring buffer, fixed-way buckets,
 *      strict probe/compare caps, exact token collision verification, and
 *      D3Node NODE_FLAG_COPY_SUFFIX (0x02u) DMTP anchor helper.
 *
 * Namespace: k14_ / K14_ (collision-free across sibling ref kits).
 *
 * Compilation contract:
 *   - Pure freestanding ISO C99 (includes only <stddef.h>, <stdint.h>,
 *     and <limits.h> in the .c file). Zero malloc/calloc/realloc/free.
 *     Zero libm. Clean `nm -u` under `-ffreestanding -fno-stack-protector -O2`.
 *   - Compile with -ffp-contract=off for exact IEEE-754 parity.
 *   - Fail-closed API contract: on any non-K14_OK return status, destination
 *     output structs/buffers remain untouched (init functions also clear the
 *     context initialized magic on error so stale contexts fail closed).
 *
 * [MODEL_ASSUMPTION] Timing & sizing notes (NOT measured Arcane silicon):
 *   - Cited external research reference (competitor_inferzero_llamacpp.md):
 *     MTP_VOCAB=65536 reduced MTP lm_head work on ~202K-248K vocabs for
 *     ~69-140 MB VRAM (+9-10% cited Pro B70 / +13-22% cited 140V decode on
 *     English/code), while regressing CJK (31.6 -> 26.7 t/s) — motivating
 *     this kit's fail-safe locale/OOV auto-disable detector.
 *   - Cited paper reference (CoPyro, arXiv:2611.27217v1): suffix retrieval
 *     improved code-edit acceptance by +2.2-5.1% at 0.24 ms cited overhead.
 *   - [MODEL_ASSUMPTION] For this C99 bounded matcher:
 *       ring_cap=4096 (16 KiB) + 1024 buckets x 4 ways x 16 B (64 KiB)
 *       = 80 KiB workspace (fits L2 cache). One 4-way bucket = 64 B (1 line).
 *       Default cap: max_probes=16, max_ctx_cmp=16 -> O(1) bounded CPU cost,
 *       estimated ~0.2-2.0 us host lookup [MODEL_ASSUMPTION], well inside
 *       K14's <0.3 ms overhead target (unverified on target hardware).
 */

#ifndef K14_VOCAB_COPYRO_H
#define K14_VOCAB_COPYRO_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

/* ---- Spec Constants ---- */
#define K14_MAX_MTP_VOCAB          65536u
#define K14_MAX_FULL_VOCAB         262144u
#define K14_OOV_SENTINEL           0xFFFFFFFFu
#define K14_MAX_DRAFT_TOPK         64u

#define K14_COPYRO_MIN_RING        16u
#define K14_COPYRO_MAX_RING        65536u
#define K14_COPYRO_MIN_BUCKETS     16u
#define K14_COPYRO_MAX_BUCKETS     32768u
#define K14_COPYRO_MAX_WAYS        8u
#define K14_COPYRO_MAX_TABLE       131072u
#define K14_COPYRO_MAX_K           16u
#define K14_COPYRO_MAX_DRAFT       16u
#define K14_COPYRO_MAX_PROBES      64u
#define K14_COPYRO_MAX_CTX_CMP     64u

/* Matches D3Node.flags bit 1 in research/spec_dmtp_d3tree_and_gpu_sampler.md */
#define K14_NODE_FLAG_COPY_SUFFIX  0x02u

/* Exact IEEE-754 binary32 bit constants (no <math.h> dependency) */
#define K14_BITS_POS_ZERO          0x00000000u
#define K14_BITS_NEG_ZERO          0x80000000u
#define K14_BITS_POS_INF           0x7F800000u
#define K14_BITS_NEG_INF           0xFF800000u
#define K14_BITS_ONE_MINUS_EPS     0x3F7FFFFFu  /* 0x1.fffffep-1f */

/* Internal initialization magic tags */
#define K14_MAGIC_LOCALE           0x4B31344Cu  /* "K14L" */
#define K14_MAGIC_VOCAB            0x4B313456u  /* "K14V" */
#define K14_MAGIC_COPYRO           0x4B313443u  /* "K14C" */

/* Auto-disable reason bitmask (k14_locale_state_t.disable_reason) */
#define K14_DIS_NONE               0x00000000u
#define K14_DIS_CJK                (1u << 0)
#define K14_DIS_HANGUL             (1u << 1)
#define K14_DIS_KANA               (1u << 2)
#define K14_DIS_ARABIC             (1u << 3)
#define K14_DIS_CYRILLIC           (1u << 4)
#define K14_DIS_INDIC              (1u << 5)
#define K14_DIS_NON_ASCII          (1u << 6)
#define K14_DIS_INVALID_UTF8       (1u << 7)
#define K14_DIS_CONSEC_OOV         (1u << 8)
#define K14_DIS_OOV_RATE           (1u << 9)
#define K14_DIS_MANUAL             (1u << 10)

/* ---- Return Codes ---- */
typedef enum {
    K14_OK = 0,
    K14_ERR_NULL = 1,
    K14_ERR_NOT_INIT = 2,
    K14_ERR_BAD_VOCAB = 3,
    K14_ERR_BAD_CFG = 4,
    K14_ERR_BAD_LEN = 5,
    K14_ERR_OUT_OF_RANGE = 6,
    K14_ERR_DUP_TOKEN = 7,
    K14_ERR_OOV = 8,
    K14_ERR_LOCALE_DISABLED = 9,
    K14_ERR_NAN_LOGIT = 10,
    K14_ERR_BAD_PARAM = 11,
    K14_ERR_OVERFLOW = 12
} k14_status_t;

/* ---- Locale / Script Safety Detector Types ---- */

typedef struct {
    /* Trigger disable if count of {CJK|Hangul|Kana|Arabic|Cyrillic|Indic}
     * codepoints reaches script_abs_limit OR permille >= script_max_permille
     * once total_cp_count >= min_script_samples. */
    uint32_t script_abs_limit;
    uint32_t script_max_permille;    /* 0..1000 */
    uint32_t min_script_samples;
    /* Trigger disable if non-ASCII codepoints (cp >= 0x80) reach
     * non_ascii_max_permille once total_cp_count >= min_non_ascii_samples. */
    uint32_t non_ascii_max_permille; /* 0..1000 */
    uint32_t min_non_ascii_samples;
    /* Trigger disable on malformed UTF-8 bytes (fail-safe against legacy
     * GBK/Shift-JIS/Big5/Win-1251 byte streams). */
    uint32_t invalid_utf8_limit;
    /* Trigger disable on consecutive OOV tokens or OOV rate crossing limit. */
    uint32_t max_consec_oov;
    uint32_t max_oov_rate_permille;  /* 0..1000 */
    uint32_t min_oov_samples;
    /* Non-zero = latch auto-disable until k14_locale_reset(). */
    uint32_t latch_disable;
} k14_locale_cfg_t;

typedef struct {
    k14_locale_cfg_t cfg;
    uint32_t initialized;
    uint32_t disabled;
    uint32_t manual_disabled;
    uint32_t disable_reason;
    /* UTF-8 incremental decode counters */
    uint64_t total_cp_count;
    uint64_t non_ascii_cp_count;
    uint64_t script_cp_count;
    uint64_t cjk_count;
    uint64_t hangul_count;
    uint64_t kana_count;
    uint64_t arabic_count;
    uint64_t cyrillic_count;
    uint64_t indic_count;
    uint64_t invalid_utf8_bytes;
    /* Token OOV counters */
    uint64_t total_tokens;
    uint64_t oov_tokens;
    uint32_t consec_oov;
    /* Pending split UTF-8 bytes across chunked update calls */
    uint8_t  utf8_pend[4];
    uint8_t  utf8_pend_len;
    uint8_t  _pad[3];
} k14_locale_state_t;

/* ---- Common-Vocab Map, Draft & Exact Verify Types ---- */

typedef struct {
    uint32_t        full_vocab_size;
    uint32_t        common_vocab_size;
    const uint32_t *compact_to_full;  /* caller-owned [common_vocab_size] */
    uint32_t       *full_to_compact;  /* caller-owned [full_vocab_size]   */
    uint32_t        initialized;
} k14_vocab_map_t;

typedef struct {
    uint32_t full_token_id;
    uint32_t compact_id;        /* K14_OOV_SENTINEL when full-vocab path used */
    float    score;             /* canonicalized IEEE-754 binary32 (-0 -> +0) */
    uint32_t used_common_vocab; /* 1 = drafted from compact head, 0 = full    */
    uint32_t disable_reason;    /* snapshot of locale disable_reason          */
} k14_draft_result_t;

typedef struct {
    uint32_t full_token_id;
    uint32_t compact_id;        /* K14_OOV_SENTINEL when full-vocab path used */
    float    score;             /* canonicalized IEEE-754 binary32            */
} k14_draft_candidate_t;

typedef struct {
    uint32_t accepted_token_id; /* ALWAYS exact full-vocab argmax (ndiff = 0) */
    uint32_t draft_token_id;
    float    target_score;
    uint32_t accepted;          /* 1 iff draft_token_id == accepted_token_id  */
} k14_verify_result_t;

/* ---- CoPyro Bounded Suffix Matcher Types ---- */

typedef struct {
    uint32_t vocab_size;      /* [1, K14_MAX_FULL_VOCAB] */
    uint32_t ngram_k;         /* [1, K14_COPYRO_MAX_K], default 4 */
    uint32_t num_buckets;     /* power of 2 in [16, 32768], default 1024 */
    uint32_t bucket_ways;     /* [1, K14_COPYRO_MAX_WAYS], default 4 */
    uint32_t max_probes;      /* [1, K14_COPYRO_MAX_PROBES], default 16 */
    uint32_t max_ctx_cmp;     /* [ngram_k, K14_COPYRO_MAX_CTX_CMP], default 16 */
    uint32_t hash_bits;       /* [1, 64], default 64 (<64 for collision stress) */
    uint32_t _pad;
    uint64_t hash_seed;       /* deterministic seed offset */
} k14_copyro_cfg_t;

/* 16-byte bucket slot. end_pos_plus1 == 0 means empty slot. */
typedef struct {
    uint64_t hash;
    uint64_t end_pos_plus1;
} k14_copyro_entry_t;

typedef struct {
    uint64_t total_written;
    uint64_t indexed_grams;
    uint64_t lookup_calls;
    uint64_t hash_hits;
    uint64_t exact_matches;
    uint64_t collision_rejects;
    uint64_t stale_skips;
    uint64_t probes_used;
} k14_copyro_stats_t;

typedef struct {
    uint32_t tokens[K14_COPYRO_MAX_DRAFT];
    uint32_t count;             /* 0 = no match */
    uint32_t matched_ctx_len;   /* verified suffix length (>= ngram_k on hit) */
    uint32_t node_flags;        /* K14_NODE_FLAG_COPY_SUFFIX when count > 0 */
    uint32_t probes_used;
    uint32_t collision_rejects;
    uint32_t stale_skips;
    uint64_t match_end_pos;     /* absolute stream index of matched k-gram end */
} k14_copyro_proposal_t;

/* DMTP D3Tree attachment descriptor (spec_dmtp_d3tree_and_gpu_sampler.md:74) */
typedef struct {
    uint32_t tokens[K14_COPYRO_MAX_DRAFT];
    uint32_t count;
    uint32_t parent_is_t1;      /* 1 = attach under T_1 (depth 2..), 0 = root A */
    uint32_t start_depth;       /* 2 when parent_is_t1, 1 when under root A */
    uint32_t node_flags;        /* K14_NODE_FLAG_COPY_SUFFIX when count > 0 */
} k14_copyro_dmtp_branch_t;

typedef struct {
    k14_copyro_cfg_t    cfg;
    uint32_t           *ring_tokens;       /* caller-owned [ring_cap] */
    k14_copyro_entry_t *table;             /* caller-owned [num_buckets * bucket_ways] */
    uint32_t            ring_cap;          /* power of 2 */
    uint32_t            ring_mask;         /* ring_cap - 1 */
    uint32_t            bucket_mask;       /* num_buckets - 1 */
    uint32_t            initialized;
    uint64_t            hash_mask;
    uint64_t            roll_pow;          /* B^(k-1) mod 2^64 */
    uint64_t            seed_offset;
    uint64_t            rolling_hash;
    uint64_t            total_written;
    k14_copyro_stats_t  stats;
} k14_copyro_t;

/* ---- Public API ---- */

const char *k14_status_str(k14_status_t st);

/* Locale / script safety detector */
k14_locale_cfg_t k14_locale_default_cfg(void);
k14_status_t k14_locale_init(k14_locale_state_t *state,
                             const k14_locale_cfg_t *cfg);
k14_status_t k14_locale_reset(k14_locale_state_t *state);
k14_status_t k14_locale_set_manual_disable(k14_locale_state_t *state,
                                           int disable);
k14_status_t k14_locale_update_utf8(k14_locale_state_t *state,
                                    const uint8_t *utf8_bytes,
                                    size_t byte_len);
k14_status_t k14_locale_flush_utf8(k14_locale_state_t *state);
k14_status_t k14_locale_record_token(k14_locale_state_t *state,
                                     const k14_vocab_map_t *map,
                                     uint32_t full_token_id);
/* Returns 1 if initialized and enabled, else 0 (fail-safe to full vocab). */
int k14_locale_is_common_vocab_enabled(const k14_locale_state_t *state);

/* Common-vocab mapping, drafting & exact full-vocab verification */
k14_status_t k14_vocab_init(k14_vocab_map_t *map,
                            uint32_t full_vocab_size,
                            uint32_t common_vocab_size,
                            const uint32_t *compact_to_full,
                            uint32_t *full_to_compact_ws);
k14_status_t k14_vocab_compact_to_full(const k14_vocab_map_t *map,
                                       uint32_t compact_id,
                                       uint32_t *out_full_id);
k14_status_t k14_vocab_full_to_compact(const k14_vocab_map_t *map,
                                       uint32_t full_id,
                                       uint32_t *out_compact_id);
k14_status_t k14_vocab_map_batch_to_full(const k14_vocab_map_t *map,
                                         const k14_locale_state_t *locale,
                                         const uint32_t *compact_ids,
                                         uint32_t count,
                                         uint32_t *out_full_ids);
k14_status_t k14_vocab_filter_logits(const k14_vocab_map_t *map,
                                     const float *full_logits,
                                     uint32_t full_len,
                                     float *out_compact_logits,
                                     uint32_t out_len);

/* Drafts from compact [C] logits ONLY when locale is enabled; returns
 * K14_ERR_LOCALE_DISABLED if compact length is passed after auto-disable.
 * Full-vocab [V] logits are always accepted (used_common_vocab = 0). */
k14_status_t k14_mtp_draft_greedy(const k14_vocab_map_t *map,
                                  const k14_locale_state_t *locale,
                                  const float *draft_logits,
                                  uint32_t draft_logits_len,
                                  k14_draft_result_t *out_draft);

k14_status_t k14_mtp_draft_topk(const k14_vocab_map_t *map,
                                const k14_locale_state_t *locale,
                                const float *draft_logits,
                                uint32_t draft_logits_len,
                                uint32_t top_k,
                                k14_draft_candidate_t *out_candidates,
                                uint32_t *out_count);

/* Exact full-vocab greedy verification (ndiff = 0 contract). */
k14_status_t k14_verify_greedy_exact(const float *target_full_logits,
                                     uint32_t full_vocab_size,
                                     uint32_t draft_full_token_id,
                                     k14_verify_result_t *out_verify);

/* Exact speculative rejection decision for T > 0 with clamped uniform u in
 * [0.0f, 0x1.fffffep-1f]. q_draft == 0.0f (OOV token) always rejects safely
 * without division by zero. */
k14_status_t k14_verify_reject_step(float p_target_draft,
                                    float q_draft,
                                    float u_clamped,
                                    int *out_accept);

/* CoPyro bounded suffix matcher */
k14_copyro_cfg_t k14_copyro_default_cfg(uint32_t vocab_size);
k14_status_t k14_copyro_init(k14_copyro_t *ctx,
                             const k14_copyro_cfg_t *cfg,
                             uint32_t *ring_ws,
                             uint32_t ring_cap,
                             k14_copyro_entry_t *table_ws,
                             uint32_t table_entries_cap);
k14_status_t k14_copyro_reset(k14_copyro_t *ctx);
k14_status_t k14_copyro_push_tokens(k14_copyro_t *ctx,
                                    const uint32_t *tokens,
                                    uint32_t count);
k14_status_t k14_copyro_push_token(k14_copyro_t *ctx, uint32_t token);
k14_status_t k14_copyro_propose(k14_copyro_t *ctx,
                                const uint32_t *query_tail,
                                uint32_t query_len,
                                uint32_t max_draft_len,
                                k14_copyro_proposal_t *out_prop);
k14_status_t k14_copyro_attach_dmtp(const k14_copyro_proposal_t *prop,
                                    int has_t1,
                                    uint32_t t1_token,
                                    k14_copyro_dmtp_branch_t *out_branch);
k14_status_t k14_copyro_get_stats(const k14_copyro_t *ctx,
                                  k14_copyro_stats_t *out_stats);

#ifdef __cplusplus
}
#endif

#endif /* K14_VOCAB_COPYRO_H */
