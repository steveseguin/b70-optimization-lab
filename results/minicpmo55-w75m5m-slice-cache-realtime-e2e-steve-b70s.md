# MiniCPM-o 5.5 Wave 7 (`W75M5M`) + `#795`/`#796`/`#797` E2E Qualification Report

- **Schema:** `arcane-minicpmo-w75m5m-e2e/v1`
- **Mode:** `live`
- **Timestamp (UTC):** `2026-12-31T07:57:19Z`
- **Overall Verdict:** **PASS**

## Suite A — `#797` Live Protocol Gate (`pipe_I` & `pipe_IS` SHM)

| Transport | `9->1` Rejected | `1->9` Rejected | `cap=1` Rows | `cap=4` Rows | `cap=9` Rows | Multi-Turn OK | Verdict |
|---|---|---|---|---|---|---|---|
| `pipe_I` | `True` | `True` | `66` | `246` | `578` | `True` | **PASS** |
| `pipe_IS` | `True` | `True` | `66` | `246` | `578` | `True` | **PASS** |

## Suite B — `#795` Comparable Per-Cap `I` / `IS` / HTTP + Content Score Gate (`#790` Non-Mixed Cohorts)

| Cohort ID | Scope | `vit_only_fps` | `engine_encode_fps` | `raw_frame_e2e_fed_fps` | `ttft_ms` | `committed_turn_done_fps` | Strict Recall | ws+CI Recall |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `pipe_I:cap1:ocr_ui:reduced_slice` | `reduced_slice` | `None` | `62.5` | `15.5751` | `64.2393` | `1.0098` | `0.0` | `0.0` |
| `pipe_I:cap1:photo_synthetic:reduced_slice` | `reduced_slice` | `None` | `62.5` | `15.6182` | `64.063` | `2.2336` | `0.0` | `0.0` |
| `pipe_I:cap4:ocr_ui:reduced_slice` | `reduced_slice` | `None` | `20.0` | `7.8272` | `127.7971` | `0.9413` | `0.1667` | `0.1667` |
| `pipe_I:cap4:photo_synthetic:reduced_slice` | `reduced_slice` | `None` | `20.0` | `7.7164` | `129.6356` | `0.9389` | `0.0` | `0.0` |
| `pipe_I:cap9:ocr_ui:fresh_full_detail` | `fresh_full_detail` | `None` | `10.5263` | `4.5305` | `220.7703` | `0.8664` | `0.3333` | `0.3333` |
| `pipe_I:cap9:photo_synthetic:fresh_full_detail` | `fresh_full_detail` | `None` | `10.6383` | `4.5484` | `219.9164` | `0.9089` | `0.0` | `0.0` |
| `pipe_IS:cap1:ocr_ui:reduced_slice` | `reduced_slice` | `None` | `62.5` | `15.6018` | `64.127` | `1.0042` | `0.0` | `0.0` |
| `pipe_IS:cap1:photo_synthetic:reduced_slice` | `reduced_slice` | `None` | `62.5` | `15.2427` | `65.6388` | `2.1961` | `0.0` | `0.0` |
| `pipe_IS:cap4:ocr_ui:reduced_slice` | `reduced_slice` | `None` | `20.0` | `7.7465` | `129.1223` | `0.9362` | `0.1667` | `0.1667` |
| `pipe_IS:cap4:photo_synthetic:reduced_slice` | `reduced_slice` | `None` | `20.0` | `7.5877` | `131.8264` | `0.9387` | `0.0` | `0.0` |
| `pipe_IS:cap9:ocr_ui:fresh_full_detail` | `fresh_full_detail` | `None` | `10.4167` | `4.5041` | `222.0514` | `0.8673` | `0.3333` | `0.3333` |
| `pipe_IS:cap9:photo_synthetic:fresh_full_detail` | `fresh_full_detail` | `None` | `10.5263` | `4.4929` | `222.6068` | `0.9066` | `0.0` | `0.0` |
| `http:cap1:ocr_ui:reduced_slice` | `reduced_slice` | `None` | `12.3457` | `3.5464` | `283.2298` | `0.8253` | `0.0` | `0.0` |
| `http:cap1:photo_synthetic:reduced_slice` | `reduced_slice` | `None` | `62.5` | `9.252` | `109.0536` | `2.7643` | `0.0` | `0.0` |
| `http:cap4:ocr_ui:reduced_slice` | `reduced_slice` | `None` | `19.2308` | `5.6651` | `179.0494` | `0.9859` | `0.3333` | `0.3333` |
| `http:cap4:photo_synthetic:reduced_slice` | `reduced_slice` | `None` | `20.0` | `5.9328` | `169.3574` | `2.3841` | `0.0` | `0.0` |
| `http:cap9:ocr_ui:fresh_full_detail` | `fresh_full_detail` | `None` | `10.3093` | `3.8122` | `263.1665` | `0.9051` | `0.3333` | `0.3333` |
| `http:cap9:photo_synthetic:fresh_full_detail` | `fresh_full_detail` | `None` | `10.4167` | `3.8748` | `258.9174` | `0.9854` | `0.0` | `0.0` |

## Suite C — Wave 7 `W75M5M` 8-Frame 1080p `screen_share_video` 3-Policy Matrix

- Mixed-scope conflation guard rejected mixed cohorts: `True`

| Policy Cohort | Scope | Opt-In | Lossless Full | Frames | Cache Hits / Misses | Steady Hit Rate | `memcmp` Parity vs Full |
|---|---|---|---|---:|---|---:|---|
| `video_1080p_8f:full:fresh_full_detail` | `fresh_full_detail` | `False` | `True` | `8` | `0 / 8` | `0.0` | `True` |
| `video_1080p_8f:exact_slice_cache:cached` | `cached` | `True` | `True` | `8` | `42 / 30` | `0.5833` | `None` |
| `video_1080p_8f:adaptive_overview:adaptive` | `adaptive` | `True` | `False` | `8` | `3 / 5` | `0.375` | `None` |

## Suite D — `#796` / Wave 7 `/v1/realtime` WebSocket `MiniCpmOEngineVideoAdapter` Gate

| Check | Verdict | Key Details |
|---|---|---|
| `ordered_frames_and_real_adapter_prefill` | **PASS** | `frame1_seq=1, frame2_seq=2, frame1_first_id=1073743604, frame2_first_id=1073743668, frame2_total_rows=64, consumed_registered_ids_ok=True, video_prompt_telemetry_turn1={'prompt_len': 151, 'registered_first_ids': [1073743604, 1073743668], 'expected_first_ids': [1073743604, 1073743668], 'active_vision_row_count': 128, 'seen_vision_row_count': 128, 'has_any_vision_row_ids': True, 'video_owners_count': 1}, video_prompt_telemetry_turn2={'prompt_len': 367, 'registered_first_ids': [1073743604, 1073743668], 'expected_first_ids': [1073743604, 1073743668], 'active_vision_row_count': 128, 'seen_vision_row_count': 128, 'has_any_vision_row_ids': True, 'video_owners_count': 1}, turn1_status=completed, turn2_status=completed` |
| `drop_stale_frame_backpressure` | **PASS** | `burst_frame_seqs=[3, 4, 5], error_count=0` |
| `response_cancellation_and_recovery` | **PASS** | `cancel_verified=True, cancel_turn_status=cancelled, cancel_status_details={'type': 'cancelled', 'reason': 'client_cancelled'}, recovery_turn_status=completed` |
| `session_reset_epoch_isolation` | **PASS** | `reset_event_received=True, reset_cancel_epoch=1, post_reset_response_status=completed, negative_leakage_ok=True, video_prompt_telemetry_post_reset={'prompt_len': 1300, 'registered_first_ids': [], 'expected_first_ids': [], 'active_vision_row_count': 0, 'seen_vision_row_count': 0, 'has_any_vision_row_ids': False, 'video_owners_count': 0}` |
| `audio_interleave_and_cache_turnover` | **PASS** | `audio_interleave_active=False, turnover_first_ids=[1073743924, 1073743988, 1073744052], post_turnover_status=completed` |

## Wave 7 Verification, Binary & Dual Audit Stamp

- **Binary & `.ze_info`:** Unified v3 SHA-256 `621bfc1ca1f6ef404676b62a46d1151b387aaa978dee45d96bb137106b31deba` (rebased on `089d165419`, dual-installed); `.ze_info` exact `(75, 6583, 19, 17, 42)` (`ok=True`, `new_or_changed=[]`, `failures=[]`); `env-check --no-allowlist` `0/69`; TU coupling `0` violations; Wave-5 `encode_rgb()` immutable (`99a48154…`).
- **Direct Card-0 Slice-Cache & Lifecycle Proofs (`dmesg DIFF=0`):**
  - Balanced (`1920x1080`, 8 frames): `94.43 → 51.29 ms` encode (`19.50 FPS` enc / `18.28 FPS` wall, `1.84×`), `42` hits / `30` misses, `8/8` bit-exact token parity.
  - Lossless (`1920x1080`, 8 frames): `177.43 → 83.71 ms` encode (`11.95 FPS` enc / `11.49 FPS` wall, `2.12×`), `42` hits / `30` misses, `8/8` bit-exact token parity.
  - Isolation & keying: cross-mode `1↔0` `0` hits / `9` misses; 1-px flip `x01=8/1` (Pillow bicubic overview diff `0`, slice0 diff `1`) & `x80=7/2` (diff `8/13`); `SHM SR/IS` `f0=0/9`, `f1=6/3` (`55 ms`), `f2=6/3` (`53 ms`), exact `#797` `9→1` collision.
  - Lifecycle & bounds: `F1` full 20 GiB Q4_K_M SHA-256 cold load `42.33 s` (deferred to vision attach); `F2` `O slice_cache_session 2` invalidated `[0, 9]`, `R` preserved `[9, 0]`, `O slice_cache_clear 1` evicted `[0, 9]`, `session 0` fail-closed; `F3` whole-picture `cached` omits `slice_hits=`; `F8` early `key > (1<<30)-2` rejection leaves SHM slot unconsumed.
  - VRAM (`+0.00 MiB` vs Wave 6): `8K=22,031.04 MiB` (W6 `22,031.05 MiB`), `131K=24,431.05 MiB` (`23.86 GiB < 27.5 GiB`, W6 `24,431.06 MiB`).
- **Strict Receipt Audit:** `tools/v211_receipt_audit.py --strict` → **`PASS (all clean)`** (`JSON 1/1`, `0` path leaks, arithmetic **`392/392`**, vision **`57/57`**); `dmesg 4209→4209 DIFF=0`.
- **Dual Read-Only Audits (v3, `P0=0 P1=0`):**
  - **Gemini 4 Carbon Pro v3:** `PASS_WITH_NITS` (`P0=0 P1=0 P2=0`) — `F1/F2/F3/F5/F6/F7/F8/F9/F10/F11` closed, `F4` deferred.
  - **Codex Astra 6.3 (`xhigh`) v3:** `PASS_WITH_NITS` (`P0=0 P1=0 P2=1`) — `F1/F2/F3/F5/F6/F7/F8/F9/F10/F11` closed, `F4` deferred; lone `P2` test nit in `F1_WEIGHTS_PROBE` case 6 fixed and verified (`3/3 OK`).


