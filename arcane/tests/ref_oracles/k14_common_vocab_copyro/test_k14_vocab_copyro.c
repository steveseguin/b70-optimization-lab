/*
 * SPDX-License-Identifier: MIT-0
 *
 * test_k14_vocab_copyro.c — Comprehensive host test suite for K14 pure
 * freestanding ISO C99 reference kit (k14_vocab_copyro.{h,c}).
 */

#include "k14_vocab_copyro.h"

#include <stdint.h>
#include <stdio.h>
#include <string.h>

static uint32_t g_tests_run = 0u;
static uint32_t g_tests_failed = 0u;

#define CHECK(cond)                                                          \
    do {                                                                     \
        g_tests_run += 1u;                                                   \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            g_tests_failed += 1u;                                            \
            return;                                                          \
        }                                                                    \
    } while (0)

/* Large scratch buffers placed in static storage (zero heap, safe stack). */
static uint32_t g_c2f_max[K14_MAX_MTP_VOCAB];
static uint32_t g_f2c_max[K14_MAX_FULL_VOCAB];
static float    g_full_logits_max[K14_MAX_FULL_VOCAB];
static float    g_compact_logits_max[K14_MAX_MTP_VOCAB];

static uint32_t g_ring_big[4096];
static k14_copyro_entry_t g_table_big[4096];

static uint32_t f32_bits(float v) {
    uint32_t u = 0u;
    memcpy(&u, &v, sizeof(u));
    return u;
}

static float bits_f32(uint32_t u) {
    float v = 0.0f;
    memcpy(&v, &u, sizeof(v));
    return v;
}

static uint32_t xorshift32(uint32_t *state) {
    uint32_t x = *state;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *state = x;
    return x;
}

/* ---- 1. Status Strings & Fail-Closed Error Paths ---- */
static void test_status_and_fail_closed(void) {
    k14_vocab_map_t map;
    k14_locale_state_t loc;
    k14_locale_cfg_t bad_lcfg;
    uint32_t c2f[4] = {10u, 2u, 7u, 5u};
    uint32_t c2f_dup[4] = {10u, 2u, 10u, 5u};
    uint32_t c2f_oob[4] = {10u, 2u, 16u, 5u};
    uint32_t f2c[16];
    float logits_v[16];
    float logits_c[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    k14_draft_result_t draft;
    k14_draft_candidate_t cands[4];
    k14_verify_result_t ver;
    uint32_t out_u = 0xDEADBEEFu;
    uint32_t out_cnt = 0xCAFEBABEu;
    uint32_t i;
    int accept = 77;

    CHECK(strcmp(k14_status_str(K14_OK), "K14_OK") == 0);
    CHECK(strcmp(k14_status_str(K14_ERR_LOCALE_DISABLED),
                 "K14_ERR_LOCALE_DISABLED") == 0);
    CHECK(strcmp(k14_status_str((k14_status_t)999), "K14_ERR_UNKNOWN") == 0);

    /* Uninitialized fail-safe */
    memset(&map, 0, sizeof(map));
    memset(&loc, 0, sizeof(loc));
    CHECK(k14_locale_is_common_vocab_enabled(NULL) == 0);
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 0);
    CHECK(k14_vocab_compact_to_full(&map, 0u, &out_u) == K14_ERR_NOT_INIT);
    CHECK(out_u == 0xDEADBEEFu);
    CHECK(k14_locale_reset(&loc) == K14_ERR_NOT_INIT);
    CHECK(k14_locale_update_utf8(&loc, (const uint8_t *)"hi", 2u) == K14_ERR_NOT_INIT);
    CHECK(k14_locale_flush_utf8(&loc) == K14_ERR_NOT_INIT);

    /* Bad locale config */
    bad_lcfg = k14_locale_default_cfg();
    bad_lcfg.script_max_permille = 1001u;
    CHECK(k14_locale_init(&loc, &bad_lcfg) == K14_ERR_BAD_CFG);
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 0);
    CHECK(k14_locale_init(&loc, NULL) == K14_OK);
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 1);
    CHECK(k14_locale_update_utf8(&loc, NULL, 0u) == K14_OK);
    CHECK(k14_locale_update_utf8(&loc, NULL, 4u) == K14_ERR_NULL);

    /* Vocab init bounds */
    CHECK(k14_vocab_init(NULL, 16u, 4u, c2f, f2c) == K14_ERR_NULL);
    CHECK(k14_vocab_init(&map, 16u, 4u, NULL, f2c) == K14_ERR_NULL);
    CHECK(k14_vocab_init(&map, 16u, 4u, c2f, NULL) == K14_ERR_NULL);
    CHECK(k14_vocab_init(&map, 0u, 4u, c2f, f2c) == K14_ERR_BAD_VOCAB);
    CHECK(k14_vocab_init(&map, K14_MAX_FULL_VOCAB + 1u, 4u, c2f, f2c) == K14_ERR_BAD_VOCAB);
    CHECK(k14_vocab_init(&map, 16u, 0u, c2f, f2c) == K14_ERR_BAD_VOCAB);
    CHECK(k14_vocab_init(&map, 16u, K14_MAX_MTP_VOCAB + 1u, c2f, f2c) == K14_ERR_BAD_VOCAB);
    CHECK(k14_vocab_init(&map, 3u, 4u, c2f, f2c) == K14_ERR_BAD_VOCAB);

    /* Sentinel preservation check on OOB before workspace touch */
    for (i = 0u; i < 16u; ++i) { f2c[i] = 0x12345678u; }
    CHECK(k14_vocab_init(&map, 16u, 4u, c2f_oob, f2c) == K14_ERR_OUT_OF_RANGE);
    CHECK(f2c[0] == 0x12345678u);
    CHECK(map.initialized == 0u);

    CHECK(k14_vocab_init(&map, 16u, 4u, c2f_dup, f2c) == K14_ERR_DUP_TOKEN);
    CHECK(map.initialized == 0u);
    CHECK(k14_vocab_compact_to_full(&map, 0u, &out_u) == K14_ERR_NOT_INIT);

    /* Valid init */
    CHECK(k14_vocab_init(&map, 16u, 4u, c2f, f2c) == K14_OK);
    CHECK(k14_vocab_compact_to_full(&map, 4u, &out_u) == K14_ERR_OUT_OF_RANGE);
    CHECK(out_u == 0xDEADBEEFu);
    CHECK(k14_vocab_full_to_compact(&map, 16u, &out_u) == K14_ERR_OUT_OF_RANGE);
    CHECK(k14_vocab_full_to_compact(&map, 3u, &out_u) == K14_ERR_OOV);
    CHECK(out_u == 0xDEADBEEFu);
    CHECK(k14_vocab_full_to_compact(&map, 7u, &out_u) == K14_OK);
    CHECK(out_u == 2u);

    /* NaN rejection leaves outputs untouched */
    for (i = 0u; i < 16u; ++i) { logits_v[i] = (float)i * 0.25f; }
    logits_v[15] = bits_f32(0x7FC00001u); /* quiet NaN at very last token */
    draft.full_token_id = 0xAAAAAAAAu;
    CHECK(k14_mtp_draft_greedy(&map, &loc, logits_v, 16u, &draft) == K14_ERR_NAN_LOGIT);
    CHECK(draft.full_token_id == 0xAAAAAAAAu);

    cands[0].full_token_id = 0xBBBBBBBBu;
    CHECK(k14_mtp_draft_topk(&map, &loc, logits_v, 16u, 4u, cands, &out_cnt) == K14_ERR_NAN_LOGIT);
    CHECK(cands[0].full_token_id == 0xBBBBBBBBu);
    CHECK(out_cnt == 0xCAFEBABEu);

    ver.accepted_token_id = 0xCCCCCCCCu;
    CHECK(k14_verify_greedy_exact(logits_v, 16u, 2u, &ver) == K14_ERR_NAN_LOGIT);
    CHECK(ver.accepted_token_id == 0xCCCCCCCCu);

    CHECK(k14_vocab_filter_logits(&map, logits_v, 16u, logits_c, 4u) == K14_ERR_NAN_LOGIT);
    CHECK(logits_c[0] == 1.0f);

    /* Bad lengths / params */
    CHECK(k14_mtp_draft_greedy(&map, &loc, logits_c, 3u, &draft) == K14_ERR_BAD_LEN);
    CHECK(k14_mtp_draft_topk(&map, &loc, logits_c, 4u, 0u, cands, &out_cnt) == K14_ERR_BAD_PARAM);
    CHECK(k14_mtp_draft_topk(&map, &loc, logits_c, 4u, K14_MAX_DRAFT_TOPK + 1u, cands, &out_cnt) == K14_ERR_BAD_PARAM);
    CHECK(k14_verify_greedy_exact(logits_c, 4u, 4u, &ver) == K14_ERR_OUT_OF_RANGE);

    /* Reject step fail-closed checks */
    CHECK(k14_verify_reject_step(0.5f, 0.5f, bits_f32(0x3F800000u), &accept) == K14_ERR_BAD_PARAM);
    CHECK(accept == 77);
    CHECK(k14_verify_reject_step(bits_f32(0x7FC00000u), 0.5f, 0.1f, &accept) == K14_ERR_BAD_PARAM);
    CHECK(k14_verify_reject_step(-0.1f, 0.5f, 0.1f, &accept) == K14_ERR_BAD_PARAM);
    CHECK(k14_verify_reject_step(0.5f, 1.1f, 0.1f, &accept) == K14_ERR_BAD_PARAM);
    CHECK(k14_verify_reject_step(0.5f, 0.5f, -0.01f, &accept) == K14_ERR_BAD_PARAM);
}

/* ---- 2. Locale / Script Safety Detector ---- */
static void test_locale_scripts_and_utf8(void) {
    k14_locale_state_t loc;
    k14_locale_cfg_t cfg;
    const char *ascii_code =
        "int add(int a, int b) { /* note \xE2\x80\x94 ok \xE2\x86\x92 fast */ return a + b; }\n";
    /* CJK: 你好世界 (U+4F60 U+597D U+4E16 U+754C) */
    const uint8_t cjk_utf8[] = {
        0xE4, 0xBD, 0xA0, 0xE5, 0xA5, 0xBD, 0xE4, 0xB8, 0x96, 0xE7, 0x95, 0x8C
    };
    /* CJK Ext-B: U+20000 (4-byte UTF-8: F0 A0 80 80) */
    const uint8_t cjk_extb[] = { 0xF0, 0xA0, 0x80, 0x80 };
    /* Kana: あいう (U+3042 U+3044 U+3046) and halfwidth ｱ (U+FF71) */
    const uint8_t kana_utf8[] = { 0xE3, 0x81, 0x82, 0xE3, 0x81, 0x84, 0xE3, 0x81, 0x86 };
    const uint8_t hw_kana[]   = { 0xEF, 0xBD, 0xB1 };
    /* Hangul: 안녕 (U+C548 U+B155) */
    const uint8_t hangul_utf8[] = { 0xEC, 0x95, 0x88, 0xEB, 0x85, 0x95 };
    /* Arabic: مرحبا */
    const uint8_t arabic_utf8[] = {
        0xD9, 0x85, 0xD8, 0xB1, 0xD8, 0xAD, 0xD8, 0xA8, 0xD8, 0xA7
    };
    /* BOM U+FEFF must NOT be classified as Arabic */
    const uint8_t bom_utf8[] = { 0xEF, 0xBB, 0xBF };
    /* Cyrillic: Привет */
    const uint8_t cyrillic_utf8[] = {
        0xD0, 0x9F, 0xD1, 0x80, 0xD0, 0xB8, 0xD0, 0xB2, 0xD0, 0xB5, 0xD1, 0x82
    };
    /* Indic (Devanagari): नमस्ते */
    const uint8_t indic_utf8[] = {
        0xE0, 0xA4, 0xA8, 0xE0, 0xA4, 0xAE, 0xE0, 0xA4, 0xB8,
        0xE0, 0xA5, 0x8D, 0xE0, 0xA4, 0xA4, 0xE0, 0xA5, 0x87
    };
    /* Thai (non-ASCII density trigger): สวัสดีครับ (10 chars) + 10 ASCII = 50% */
    const uint8_t thai_mixed[] =
        "hello12345\xE0\xB8\xAA\xE0\xB8\xA7\xE0\xB8\xB1\xE0\xB8\xAA\xE0\xB8\x94\xE0\xB8\xB5";
    /* Invalid UTF-8 sequences */
    const uint8_t overlong2[]  = { 0xC0, 0xAF };
    const uint8_t overlong3[]  = { 0xE0, 0x80, 0xAF };
    const uint8_t surrogate[]  = { 0xED, 0xA0, 0x80 };
    const uint8_t above_max[]  = { 0xF4, 0x90, 0x80, 0x80 };
    const uint8_t corrupt_then_cjk[] = { 0x80, 0xE4, 0xBD, 0xA0 };
    size_t i;

    CHECK(k14_locale_init(&loc, NULL) == K14_OK);

    /* English + code + sparse typography stays enabled */
    CHECK(k14_locale_update_utf8(&loc, (const uint8_t *)ascii_code,
                                 strlen(ascii_code)) == K14_OK);
    CHECK(k14_locale_flush_utf8(&loc) == K14_OK);
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 1);
    CHECK(loc.script_cp_count == 0u);
    CHECK(loc.non_ascii_cp_count == 2u);

    /* Long English (1000 bytes) + 3 Han chars stays enabled; 4th trips CJK */
    CHECK(k14_locale_reset(&loc) == K14_OK);
    for (i = 0u; i < 1000u; ++i) {
        uint8_t ch = (uint8_t)'a';
        CHECK(k14_locale_update_utf8(&loc, &ch, 1u) == K14_OK);
    }
    CHECK(k14_locale_update_utf8(&loc, cjk_utf8, 9u) == K14_OK); /* 3 chars */
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 1);
    CHECK(k14_locale_update_utf8(&loc, cjk_utf8 + 9u, 3u) == K14_OK); /* 4th */
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 0);
    CHECK((loc.disable_reason & K14_DIS_CJK) != 0u);

    /* Mixed English + 1 CJK char inside short prompt trips permille limit */
    CHECK(k14_locale_reset(&loc) == K14_OK);
    CHECK(k14_locale_update_utf8(&loc, (const uint8_t *)"Translate ", 10u) == K14_OK);
    CHECK(k14_locale_update_utf8(&loc, cjk_utf8, 3u) == K14_OK);
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 0);
    CHECK((loc.disable_reason & K14_DIS_CJK) != 0u);

    /* Byte-by-byte streaming split of 4-byte CJK Ext-B */
    CHECK(k14_locale_reset(&loc) == K14_OK);
    for (i = 0u; i < sizeof(cjk_extb); ++i) {
        CHECK(k14_locale_update_utf8(&loc, &cjk_extb[i], 1u) == K14_OK);
    }
    CHECK(loc.cjk_count == 1u);
    CHECK(loc.invalid_utf8_bytes == 0u);
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 0);
    CHECK((loc.disable_reason & K14_DIS_CJK) != 0u);

    /* Kana & halfwidth Kana */
    CHECK(k14_locale_reset(&loc) == K14_OK);
    CHECK(k14_locale_update_utf8(&loc, kana_utf8, sizeof(kana_utf8)) == K14_OK);
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 0);
    CHECK((loc.disable_reason & K14_DIS_KANA) != 0u);

    CHECK(k14_locale_reset(&loc) == K14_OK);
    CHECK(k14_locale_update_utf8(&loc, hw_kana, sizeof(hw_kana)) == K14_OK);
    CHECK(loc.kana_count == 1u);
    CHECK((loc.disable_reason & K14_DIS_KANA) != 0u);

    /* Hangul */
    CHECK(k14_locale_reset(&loc) == K14_OK);
    CHECK(k14_locale_update_utf8(&loc, hangul_utf8, sizeof(hangul_utf8)) == K14_OK);
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 0);
    CHECK((loc.disable_reason & K14_DIS_HANGUL) != 0u);

    /* BOM is NOT Arabic; real Arabic IS */
    CHECK(k14_locale_reset(&loc) == K14_OK);
    CHECK(k14_locale_update_utf8(&loc, bom_utf8, sizeof(bom_utf8)) == K14_OK);
    CHECK(loc.arabic_count == 0u);
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 1);
    CHECK(k14_locale_update_utf8(&loc, arabic_utf8, sizeof(arabic_utf8)) == K14_OK);
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 0);
    CHECK((loc.disable_reason & K14_DIS_ARABIC) != 0u);

    /* Cyrillic */
    CHECK(k14_locale_reset(&loc) == K14_OK);
    CHECK(k14_locale_update_utf8(&loc, cyrillic_utf8, sizeof(cyrillic_utf8)) == K14_OK);
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 0);
    CHECK((loc.disable_reason & K14_DIS_CYRILLIC) != 0u);

    /* Indic */
    CHECK(k14_locale_reset(&loc) == K14_OK);
    CHECK(k14_locale_update_utf8(&loc, indic_utf8, sizeof(indic_utf8)) == K14_OK);
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 0);
    CHECK((loc.disable_reason & K14_DIS_INDIC) != 0u);

    /* High non-ASCII density (Thai) */
    CHECK(k14_locale_reset(&loc) == K14_OK);
    CHECK(k14_locale_update_utf8(&loc, thai_mixed, sizeof(thai_mixed) - 1u) == K14_OK);
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 0);
    CHECK((loc.disable_reason & K14_DIS_NON_ASCII) != 0u);

    /* Invalid UTF-8 cases */
    CHECK(k14_locale_reset(&loc) == K14_OK);
    CHECK(k14_locale_update_utf8(&loc, overlong2, sizeof(overlong2)) == K14_OK);
    CHECK(loc.invalid_utf8_bytes == 2u);
    CHECK((loc.disable_reason & K14_DIS_INVALID_UTF8) != 0u);

    CHECK(k14_locale_reset(&loc) == K14_OK);
    CHECK(k14_locale_update_utf8(&loc, overlong3, sizeof(overlong3)) == K14_OK);
    CHECK(loc.invalid_utf8_bytes >= 1u);
    CHECK((loc.disable_reason & K14_DIS_INVALID_UTF8) != 0u);

    CHECK(k14_locale_reset(&loc) == K14_OK);
    CHECK(k14_locale_update_utf8(&loc, surrogate, sizeof(surrogate)) == K14_OK);
    CHECK(loc.invalid_utf8_bytes >= 1u);
    CHECK((loc.disable_reason & K14_DIS_INVALID_UTF8) != 0u);

    CHECK(k14_locale_reset(&loc) == K14_OK);
    CHECK(k14_locale_update_utf8(&loc, above_max, sizeof(above_max)) == K14_OK);
    CHECK(loc.invalid_utf8_bytes >= 1u);
    CHECK((loc.disable_reason & K14_DIS_INVALID_UTF8) != 0u);

    /* Corrupt lead byte followed by valid CJK resyncs cleanly */
    CHECK(k14_locale_reset(&loc) == K14_OK);
    CHECK(k14_locale_update_utf8(&loc, corrupt_then_cjk, sizeof(corrupt_then_cjk)) == K14_OK);
    CHECK(loc.invalid_utf8_bytes == 1u);
    CHECK(loc.cjk_count == 1u);
    CHECK((loc.disable_reason & (K14_DIS_INVALID_UTF8 | K14_DIS_CJK)) ==
          (K14_DIS_INVALID_UTF8 | K14_DIS_CJK));

    /* Truncated trailing UTF-8 flagged on flush */
    CHECK(k14_locale_reset(&loc) == K14_OK);
    CHECK(k14_locale_update_utf8(&loc, cjk_utf8, 2u) == K14_OK);
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 1);
    CHECK(k14_locale_flush_utf8(&loc) == K14_OK);
    CHECK(loc.invalid_utf8_bytes == 2u);
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 0);
    CHECK((loc.disable_reason & K14_DIS_INVALID_UTF8) != 0u);

    /* Manual disable cannot undo latched auto-disable */
    CHECK(k14_locale_set_manual_disable(&loc, 1) == K14_OK);
    CHECK((loc.disable_reason & K14_DIS_MANUAL) != 0u);
    CHECK(k14_locale_set_manual_disable(&loc, 0) == K14_OK);
    CHECK((loc.disable_reason & K14_DIS_MANUAL) == 0u);
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 0);

    /* Non-latching config allows recovery on manual toggle */
    cfg = k14_locale_default_cfg();
    cfg.latch_disable = 0u;
    CHECK(k14_locale_init(&loc, &cfg) == K14_OK);
    CHECK(k14_locale_set_manual_disable(&loc, 1) == K14_OK);
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 0);
    CHECK(k14_locale_set_manual_disable(&loc, 0) == K14_OK);
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 1);
}

/* ---- 3. OOV Fallback & Disabled-Mode Guardrails ---- */
static void test_oov_fallback_and_guard(void) {
    k14_vocab_map_t map;
    k14_locale_state_t loc;
    uint32_t c2f[4] = {12u, 3u, 9u, 0u};
    uint32_t f2c[16];
    float logits_c[4] = {0.1f, 0.2f, 0.9f, 0.3f};
    float logits_v[16];
    uint32_t batch_in[2] = {0u, 2u};
    uint32_t batch_out[2] = {99u, 99u};
    k14_draft_result_t draft;
    k14_draft_candidate_t cands[4];
    uint32_t cnt = 0u;
    uint32_t i;

    for (i = 0u; i < 16u; ++i) { logits_v[i] = -1.0f; }
    logits_v[15] = 4.25f; /* OOV winner */

    CHECK(k14_vocab_init(&map, 16u, 4u, c2f, f2c) == K14_OK);
    CHECK(k14_locale_init(&loc, NULL) == K14_OK);

    /* 2 consecutive OOV then 1 in-vocab hit resets streak */
    CHECK(k14_locale_record_token(&loc, &map, 14u) == K14_OK);
    CHECK(k14_locale_record_token(&loc, &map, 15u) == K14_OK);
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 1);
    CHECK(k14_locale_record_token(&loc, &map, 12u) == K14_OK);
    CHECK(loc.consec_oov == 0u);
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 1);

    /* Out-of-range token leaves counters untouched */
    CHECK(k14_locale_record_token(&loc, &map, 16u) == K14_ERR_OUT_OF_RANGE);
    CHECK(loc.total_tokens == 3u);

    /* 3 consecutive OOV trips auto-disable */
    CHECK(k14_locale_record_token(&loc, &map, 1u) == K14_OK);
    CHECK(k14_locale_record_token(&loc, &map, 4u) == K14_OK);
    CHECK(k14_locale_record_token(&loc, &map, 5u) == K14_OK);
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 0);
    CHECK((loc.disable_reason & K14_DIS_CONSEC_OOV) != 0u);

    /* Compact path is now strictly blocked (fail-closed) */
    draft.full_token_id = 777u;
    CHECK(k14_mtp_draft_greedy(&map, &loc, logits_c, 4u, &draft) == K14_ERR_LOCALE_DISABLED);
    CHECK(draft.full_token_id == 777u);
    CHECK(k14_mtp_draft_topk(&map, &loc, logits_c, 4u, 2u, cands, &cnt) == K14_ERR_LOCALE_DISABLED);
    CHECK(k14_vocab_map_batch_to_full(&map, &loc, batch_in, 2u, batch_out) == K14_ERR_LOCALE_DISABLED);
    CHECK(batch_out[0] == 99u);

    /* Full-vocab fallback STILL works cleanly */
    CHECK(k14_mtp_draft_greedy(&map, &loc, logits_v, 16u, &draft) == K14_OK);
    CHECK(draft.full_token_id == 15u);
    CHECK(draft.compact_id == K14_OOV_SENTINEL);
    CHECK(draft.used_common_vocab == 0u);

    /* OOV-rate trigger (without reaching consec_oov=3) */
    CHECK(k14_locale_reset(&loc) == K14_OK);
    for (i = 0u; i < 16u; ++i) {
        /* 1 OOV every 4 tokens => 25% > 15% at 16 samples, max streak = 1 */
        uint32_t tok = ((i % 4u) == 0u) ? 14u : 12u;
        CHECK(k14_locale_record_token(&loc, &map, tok) == K14_OK);
    }
    CHECK(k14_locale_is_common_vocab_enabled(&loc) == 0);
    CHECK((loc.disable_reason & K14_DIS_OOV_RATE) != 0u);
    CHECK((loc.disable_reason & K14_DIS_CONSEC_OOV) == 0u);
}

/* ---- 4. ndiff=0 Full-Vocab Verify Equivalence + Ties + Max Vocab ---- */
static void test_ndiff0_and_max_vocab(void) {
    k14_vocab_map_t map;
    k14_locale_state_t loc;
    uint32_t c2f[8] = {20u, 5u, 11u, 2u, 29u, 0u, 15u, 7u};
    uint32_t f2c[32];
    float full_l[32];
    float comp_l[8];
    k14_draft_result_t draft;
    k14_draft_candidate_t topk[8];
    k14_draft_candidate_t ref_all[8];
    k14_verify_result_t ver;
    uint32_t topk_cnt = 0u;
    uint32_t rng = 0x13579BDFu;
    uint32_t step;
    uint32_t i, j;
    uint32_t oov_catches = 0u;
    uint32_t matches = 0u;
    uint32_t batch_ids[3] = {0u, 3u, 5u};
    uint32_t batch_full[3];
    int accept = 0;

    CHECK(k14_vocab_init(&map, 32u, 8u, c2f, f2c) == K14_OK);
    CHECK(k14_locale_init(&loc, NULL) == K14_OK);

    /* Batch map check */
    CHECK(k14_vocab_map_batch_to_full(&map, &loc, batch_ids, 3u, batch_full) == K14_OK);
    CHECK(batch_full[0] == 20u && batch_full[1] == 2u && batch_full[2] == 0u);

    /* Tie-break & -0.0f canonicalization check (lowest full_token_id wins) */
    for (i = 0u; i < 8u; ++i) { comp_l[i] = bits_f32(K14_BITS_NEG_ZERO); }
    CHECK(k14_mtp_draft_greedy(&map, &loc, comp_l, 8u, &draft) == K14_OK);
    CHECK(draft.full_token_id == 0u);
    CHECK(draft.compact_id == 5u);
    CHECK(f32_bits(draft.score) == K14_BITS_POS_ZERO);

    /* Top-K check vs naive O(N^2) sort with -Inf, +Inf, -0.0f, ties */
    comp_l[0] = 2.0f;
    comp_l[1] = bits_f32(K14_BITS_POS_INF);
    comp_l[2] = 2.0f;
    comp_l[3] = bits_f32(K14_BITS_NEG_INF);
    comp_l[4] = bits_f32(K14_BITS_NEG_ZERO);
    comp_l[5] = 0.0f;
    comp_l[6] = bits_f32(K14_BITS_POS_INF);
    comp_l[7] = 2.0f;
    for (i = 0u; i < 8u; ++i) {
        ref_all[i].full_token_id = c2f[i];
        ref_all[i].compact_id = i;
        ref_all[i].score = (f32_bits(comp_l[i]) == K14_BITS_NEG_ZERO) ? 0.0f : comp_l[i];
    }
    for (i = 0u; i < 8u; ++i) {
        for (j = i + 1u; j < 8u; ++j) {
            if (ref_all[j].score > ref_all[i].score ||
                (ref_all[j].score == ref_all[i].score &&
                 ref_all[j].full_token_id < ref_all[i].full_token_id)) {
                k14_draft_candidate_t tmp = ref_all[i];
                ref_all[i] = ref_all[j];
                ref_all[j] = tmp;
            }
        }
    }
    CHECK(k14_mtp_draft_topk(&map, &loc, comp_l, 8u, 8u, topk, &topk_cnt) == K14_OK);
    CHECK(topk_cnt == 8u);
    for (i = 0u; i < 8u; ++i) {
        CHECK(topk[i].full_token_id == ref_all[i].full_token_id);
        CHECK(topk[i].compact_id == ref_all[i].compact_id);
        CHECK(f32_bits(topk[i].score) == f32_bits(ref_all[i].score));
    }

    /* 256-step ndiff=0 equivalence loop (compact draft -> full target verify) */
    for (step = 0u; step < 256u; ++step) {
        uint32_t oracle_best = 0u;
        float oracle_score = 0.0f;
        for (i = 0u; i < 32u; ++i) {
            int32_t r = (int32_t)(xorshift32(&rng) % 11u) - 5;
            full_l[i] = (float)r;
        }
        /* Naive full-vocab oracle */
        for (i = 0u; i < 32u; ++i) {
            if (i == 0u || full_l[i] > oracle_score) {
                oracle_score = full_l[i];
                oracle_best = i;
            }
        }
        CHECK(k14_vocab_filter_logits(&map, full_l, 32u, comp_l, 8u) == K14_OK);
        CHECK(k14_mtp_draft_greedy(&map, &loc, comp_l, 8u, &draft) == K14_OK);
        CHECK(draft.used_common_vocab == 1u);
        CHECK(k14_verify_greedy_exact(full_l, 32u, draft.full_token_id, &ver) == K14_OK);
        /* EXACT ndiff=0 invariant! */
        CHECK(ver.accepted_token_id == oracle_best);
        CHECK(f32_bits(ver.target_score) == f32_bits(oracle_score));
        if (ver.accepted != 0u) {
            CHECK(draft.full_token_id == oracle_best);
            matches += 1u;
        } else {
            oov_catches += 1u;
        }
    }
    CHECK(matches > 0u && oov_catches > 0u);

    /* Stochastic reject step check (T > 0) */
    CHECK(k14_verify_reject_step(0.8f, 0.0f, 0.0f, &accept) == K14_OK);
    CHECK(accept == 0); /* OOV q=0 never divides by zero, always rejects */
    CHECK(k14_verify_reject_step(0.6f, 0.4f, bits_f32(K14_BITS_ONE_MINUS_EPS), &accept) == K14_OK);
    CHECK(accept == 1);
    CHECK(k14_verify_reject_step(0.4f, 0.4f, bits_f32(K14_BITS_ONE_MINUS_EPS), &accept) == K14_OK);
    CHECK(accept == 1);
    CHECK(k14_verify_reject_step(0.25f, 0.5f, 0.499f, &accept) == K14_OK);
    CHECK(accept == 1);
    CHECK(k14_verify_reject_step(0.25f, 0.5f, 0.5f, &accept) == K14_OK);
    CHECK(accept == 0);

    /* Exact maximum bounds: FULL=262144, MTP_VOCAB=65536 */
    for (i = 0u; i < K14_MAX_MTP_VOCAB; ++i) {
        g_c2f_max[i] = K14_MAX_FULL_VOCAB - 1u - (i * 3u);
    }
    CHECK(k14_vocab_init(&map, K14_MAX_FULL_VOCAB, K14_MAX_MTP_VOCAB,
                         g_c2f_max, g_f2c_max) == K14_OK);
    for (i = 0u; i < K14_MAX_FULL_VOCAB; ++i) {
        g_full_logits_max[i] = -2.0f;
    }
    g_full_logits_max[g_c2f_max[65535u]] = 9.5f;
    CHECK(k14_vocab_filter_logits(&map, g_full_logits_max, K14_MAX_FULL_VOCAB,
                                  g_compact_logits_max, K14_MAX_MTP_VOCAB) == K14_OK);
    CHECK(k14_mtp_draft_greedy(&map, &loc, g_compact_logits_max,
                               K14_MAX_MTP_VOCAB, &draft) == K14_OK);
    CHECK(draft.compact_id == 65535u);
    CHECK(draft.full_token_id == g_c2f_max[65535u]);
    CHECK(k14_verify_greedy_exact(g_full_logits_max, K14_MAX_FULL_VOCAB,
                                  draft.full_token_id, &ver) == K14_OK);
    CHECK(ver.accepted == 1u);
    CHECK(ver.accepted_token_id == g_c2f_max[65535u]);
    /* Inject OOV winner outside common 65K */
    g_full_logits_max[1u] = 12.0f;
    CHECK(k14_verify_greedy_exact(g_full_logits_max, K14_MAX_FULL_VOCAB,
                                  draft.full_token_id, &ver) == K14_OK);
    CHECK(ver.accepted == 0u);
    CHECK(ver.accepted_token_id == 1u);
}

/* ---- 5. CoPyro Suffix Matching, Wraparound, Collision & DMTP Hook ---- */
static void test_copyro_suffix_matcher(void) {
    k14_copyro_t ctx;
    k14_copyro_cfg_t cfg;
    uint32_t ring_small[16];
    k14_copyro_entry_t table_small[16 * 8];
    k14_copyro_proposal_t prop;
    k14_copyro_dmtp_branch_t branch;
    k14_copyro_stats_t stats;
    uint32_t i;

    /* Code-edit repetitive span + longer-context preference */
    const uint32_t code_hist[] = {
        /* 0..9: older occurrence with shorter prefix context */
        99u, 10u, 11u, 12u, 13u, 101u, 102u, 103u, 104u, 105u,
        /* 10..20: newer occurrence with matching extra prefix (88u) */
        88u, 10u, 11u, 12u, 13u, 201u, 202u, 203u, 204u, 205u, 206u,
        /* 21..25: current tail matching 88, 10, 11, 12, 13 */
        88u, 10u, 11u, 12u, 13u
    };
    const uint32_t tail_only_k[] = {10u, 11u, 12u, 13u};
    const uint32_t tail_long[]   = {88u, 10u, 11u, 12u, 13u};
    const uint32_t tail_short_prefix[] = {99u, 10u, 11u, 12u, 13u};
    const uint32_t tail_unseen[] = {7u, 7u, 7u, 7u};

    /* Init fail-closed checks */
    cfg = k14_copyro_default_cfg(1024u);
    CHECK(k14_copyro_init(&ctx, &cfg, g_ring_big, 15u, g_table_big, 4096u) == K14_ERR_BAD_CFG);
    CHECK(ctx.initialized == 0u);
    CHECK(k14_copyro_init(&ctx, &cfg, g_ring_big, 4096u, g_table_big, 4095u) == K14_ERR_BAD_LEN);
    cfg.hash_bits = 0u;
    CHECK(k14_copyro_init(&ctx, &cfg, g_ring_big, 4096u, g_table_big, 4096u) == K14_ERR_BAD_CFG);
    cfg = k14_copyro_default_cfg(1024u);
    cfg.max_ctx_cmp = 2u; /* < ngram_k=4 */
    CHECK(k14_copyro_init(&ctx, &cfg, g_ring_big, 4096u, g_table_big, 4096u) == K14_ERR_BAD_CFG);

    cfg = k14_copyro_default_cfg(1024u);
    CHECK(k14_copyro_init(&ctx, &cfg, g_ring_big, 4096u, g_table_big, 4096u) == K14_OK);

    /* Fail-closed push (OOB token halfway leaves state untouched) */
    {
        uint32_t bad_batch[3] = {1u, 2u, 1024u};
        CHECK(k14_copyro_push_tokens(&ctx, bad_batch, 3u) == K14_ERR_OUT_OF_RANGE);
        CHECK(k14_copyro_get_stats(&ctx, &stats) == K14_OK);
        CHECK(stats.total_written == 0u);
    }

    /* Self-tail-only occurrence yields 0 continuation tokens */
    CHECK(k14_copyro_push_tokens(&ctx, tail_only_k, 4u) == K14_OK);
    CHECK(k14_copyro_propose(&ctx, tail_only_k, 4u, 4u, &prop) == K14_OK);
    CHECK(prop.count == 0u);
    CHECK(prop.node_flags == 0u);

    /* Full code-edit history */
    CHECK(k14_copyro_reset(&ctx) == K14_OK);
    CHECK(k14_copyro_push_tokens(&ctx, code_hist,
                                 (uint32_t)(sizeof(code_hist) / sizeof(code_hist[0]))) == K14_OK);

    /* Query with extra prefix 88u -> picks 201, 202, 203, 204 */
    CHECK(k14_copyro_propose(&ctx, tail_long, 5u, 4u, &prop) == K14_OK);
    CHECK(prop.count == 4u);
    CHECK(prop.matched_ctx_len == 5u);
    CHECK(prop.node_flags == K14_NODE_FLAG_COPY_SUFFIX);
    CHECK(prop.match_end_pos == 14u);
    CHECK(prop.tokens[0] == 201u && prop.tokens[1] == 202u &&
          prop.tokens[2] == 203u && prop.tokens[3] == 204u);

    /* Query with extra prefix 99u -> prefers older 101..104 (longer match!) */
    CHECK(k14_copyro_propose(&ctx, tail_short_prefix, 5u, 4u, &prop) == K14_OK);
    CHECK(prop.count == 4u);
    CHECK(prop.matched_ctx_len == 5u);
    CHECK(prop.match_end_pos == 4u);
    CHECK(prop.tokens[0] == 101u && prop.tokens[1] == 102u &&
          prop.tokens[2] == 103u && prop.tokens[3] == 104u);

    /* Fail-closed propose with OOB query token leaves out_prop & stats untouched */
    {
        uint32_t bad_q[4] = {10u, 11u, 12u, 9999u};
        uint64_t calls_before = 0u;
        CHECK(k14_copyro_get_stats(&ctx, &stats) == K14_OK);
        calls_before = stats.lookup_calls;
        CHECK(k14_copyro_propose(&ctx, bad_q, 4u, 4u, &prop) == K14_ERR_OUT_OF_RANGE);
        CHECK(prop.tokens[0] == 101u);
        CHECK(k14_copyro_get_stats(&ctx, &stats) == K14_OK);
        CHECK(stats.lookup_calls == calls_before);
    }

    /* DMTP attach hook (spec_dmtp_d3tree_and_gpu_sampler.md:74) */
    CHECK(k14_copyro_attach_dmtp(&prop, 1, 101u, &branch) == K14_OK);
    CHECK(branch.parent_is_t1 == 1u);
    CHECK(branch.start_depth == 2u);
    CHECK(branch.count == 3u);
    CHECK(branch.node_flags == K14_NODE_FLAG_COPY_SUFFIX);
    CHECK(branch.tokens[0] == 102u && branch.tokens[1] == 103u && branch.tokens[2] == 104u);

    CHECK(k14_copyro_attach_dmtp(&prop, 1, 999u, &branch) == K14_OK);
    CHECK(branch.parent_is_t1 == 0u);
    CHECK(branch.start_depth == 1u);
    CHECK(branch.count == 4u);
    CHECK(branch.node_flags == K14_NODE_FLAG_COPY_SUFFIX);
    CHECK(branch.tokens[0] == 101u);

    /* Single-token match equal to T_1 -> empty branch (already covered by T_1) */
    prop.count = 1u;
    prop.tokens[0] = 101u;
    CHECK(k14_copyro_attach_dmtp(&prop, 1, 101u, &branch) == K14_OK);
    CHECK(branch.count == 0u && branch.node_flags == 0u);

    /* Ring wraparound & stale-entry skip check (ring_cap = 16) */
    cfg = k14_copyro_default_cfg(512u);
    cfg.ngram_k = 4u;
    cfg.num_buckets = 16u;
    cfg.bucket_ways = 8u;
    cfg.max_probes = 8u;
    cfg.max_ctx_cmp = 16u;
    CHECK(k14_copyro_init(&ctx, &cfg, ring_small, 16u, table_small, 16u * 8u) == K14_OK);
    /* Push unique early gram [50,51,52,53] + continuation [54,55] */
    {
        uint32_t early[6] = {50u, 51u, 52u, 53u, 54u, 55u};
        CHECK(k14_copyro_push_tokens(&ctx, early, 6u) == K14_OK);
    }
    /* Push 40 distinct filler tokens to overwrite ring slot 0..3 completely */
    for (i = 0u; i < 40u; ++i) {
        CHECK(k14_copyro_push_token(&ctx, 100u + i) == K14_OK);
    }
    /* Query evicted [50,51,52,53] -> MUST NOT match corrupted ring bytes! */
    {
        uint32_t evicted[4] = {50u, 51u, 52u, 53u};
        CHECK(k14_copyro_propose(&ctx, evicted, 4u, 4u, &prop) == K14_OK);
        CHECK(prop.count == 0u);
        CHECK(prop.stale_skips >= 1u);
    }
    /* Check live boundary gram starting at exact valid_start (46-16=30 -> token 124) */
    {
        uint32_t live_boundary[4] = {124u, 125u, 126u, 127u};
        CHECK(k14_copyro_propose(&ctx, live_boundary, 4u, 3u, &prop) == K14_OK);
        CHECK(prop.count == 3u);
        CHECK(prop.tokens[0] == 128u && prop.tokens[1] == 129u && prop.tokens[2] == 130u);
    }
    /* Check straddling gram starting at valid_start - 1 (token 123) -> MUST miss */
    {
        uint32_t straddle[4] = {123u, 124u, 125u, 126u};
        CHECK(k14_copyro_propose(&ctx, straddle, 4u, 3u, &prop) == K14_OK);
        CHECK(prop.count == 0u);
    }

    /* Forced hash-collision stress test (hash_bits = 1u -> ~50% collide!) */
    cfg = k14_copyro_default_cfg(512u);
    cfg.ngram_k = 4u;
    cfg.num_buckets = 16u;
    cfg.bucket_ways = 8u;
    cfg.max_probes = 8u;
    cfg.hash_bits = 1u;
    CHECK(k14_copyro_init(&ctx, &cfg, ring_small, 16u, table_small, 16u * 8u) == K14_OK);
    {
        uint32_t seq[12] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u};
        CHECK(k14_copyro_push_tokens(&ctx, seq, 12u) == K14_OK);
    }
    /* Push unseen query patterns until at least one genuinely hits the 1-bit hash */
    {
        uint32_t total_col_rejects = 0u;
        uint32_t q[4];
        for (i = 0u; i < 16u; ++i) {
            q[0] = 300u + i; q[1] = 301u + i; q[2] = 302u + i; q[3] = 303u + i;
            CHECK(k14_copyro_propose(&ctx, q, 4u, 4u, &prop) == K14_OK);
            CHECK(prop.count == 0u); /* ZERO false positives allowed! */
            total_col_rejects += prop.collision_rejects;
        }
        CHECK(total_col_rejects > 0u);
    }
    /* Oldest [1,2,3,4] was evicted by 9th colliding gram (8-way cap);
     * verify [2,3,4,5] (still inside the 8 most recent entries) matches amidst collisions! */
    {
        uint32_t evicted_by_way[4] = {1u, 2u, 3u, 4u};
        uint32_t genuine[4] = {2u, 3u, 4u, 5u};
        CHECK(k14_copyro_propose(&ctx, evicted_by_way, 4u, 3u, &prop) == K14_OK);
        CHECK(prop.count == 0u);
        CHECK(k14_copyro_propose(&ctx, genuine, 4u, 3u, &prop) == K14_OK);
        CHECK(prop.count == 3u);
        CHECK(prop.tokens[0] == 6u && prop.tokens[1] == 7u && prop.tokens[2] == 8u);
        CHECK(prop.collision_rejects > 0u);
    }
    /* Strictly bounded max_probes check */
    cfg.max_probes = 2u;
    CHECK(k14_copyro_init(&ctx, &cfg, ring_small, 16u, table_small, 16u * 8u) == K14_OK);
    {
        uint32_t seq[12] = {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 9u, 10u, 11u, 12u};
        CHECK(k14_copyro_push_tokens(&ctx, seq, 12u) == K14_OK);
        CHECK(k14_copyro_propose(&ctx, tail_unseen, 4u, 4u, &prop) == K14_OK);
        CHECK(prop.probes_used <= 2u);
    }
    /* Rolling hash exactness vs repeated push over 1000 tokens (large ring) */
    cfg = k14_copyro_default_cfg(256u);
    cfg.ngram_k = 4u;
    CHECK(k14_copyro_init(&ctx, &cfg, g_ring_big, 4096u, g_table_big, 4096u) == K14_OK);
    {
        uint32_t pat[8] = {42u, 43u, 44u, 45u, 77u, 78u, 79u, 80u};
        uint32_t rng = 0xCAFE1234u;
        CHECK(k14_copyro_push_tokens(&ctx, pat, 8u) == K14_OK);
        for (i = 0u; i < 1000u; ++i) {
            CHECK(k14_copyro_push_token(&ctx, xorshift32(&rng) % 200u) == K14_OK);
        }
        CHECK(k14_copyro_propose(&ctx, pat, 4u, 4u, &prop) == K14_OK);
        CHECK(prop.count == 4u);
        CHECK(prop.tokens[0] == 77u && prop.tokens[1] == 78u &&
              prop.tokens[2] == 79u && prop.tokens[3] == 80u);
    }
}

int main(void) {
    test_status_and_fail_closed();
    test_locale_scripts_and_utf8();
    test_oov_fallback_and_guard();
    test_ndiff0_and_max_vocab();
    test_copyro_suffix_matcher();

    printf("K14 test suite: %u checks run, %u failed\n",
           g_tests_run, g_tests_failed);
    return (g_tests_failed == 0u) ? 0 : 1;
}
