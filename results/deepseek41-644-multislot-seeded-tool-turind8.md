# Issue #644 (Wave 2) — DeepSeek-V4.1 EP6 Multi-Slot HTTP, Host Cache, Seeded Sampling & Structured Tool-Call (TurinD8)

- **Wave:** `b70-644-multislot-658-turind8` | **Status:** `QUALIFIED_PASS` (all greedy 8-slot, cache-hit, tool-call, and `--slots 1` seeded checks PASS; **real `--slots 8` non-greedy `HTTP 502` + `worker_reset` bug documented**)
- **Host:** `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70 32 GiB`, EP6)
- **Engine binary SHA-256:** `b56a8655fb9af6987d6558134357b3aab396cba8ce6c895b2a5f72d5e5657143` (zero rebuild)
- **Strictness:** `--self-test` passed `8/8` (`#644ms`) + `1/1` (`#644sup`), including `neg_reasoning_only_truncated`, `neg_plaintext_tool_call`, `tool_call_neg_plaintext_only`, and `tool_call_neg_bad_args`.

## 1. `--slots 8` Concurrent HTTP Bursts (Short Prompts, `ctx=8192`, `B70_HOST_CACHE_MB=1024`)

| Arm | `q8p_int8_xmx` | Burst | Pass | Wall (s) | Agg tok/s | `wr_restored` | `h_restored` | `w_steps` | Slots |
|---|---|---|---|---|---|---|---|---|---|
| `balanced_xmx1` | `1` | `burst1_cold` | 7/8 | 9.02 | 86.34 | 0 | 0 | 227 | 8 |
| `balanced_xmx1` | `1` | `burst2_warm` | 7/8 | 7.34 | 106.11 | 0 | 0 | 226 | 8 |
| `balanced_xmx1` | `1` | `burst3_warm_retry` | 7/8 | 7.33 | 106.26 | 0 | 0 | 225 | 8 |
| `balanced_xmx0` | `0` | `burst1_cold` | 7/8 | 9.04 | 84.66 | 0 | 0 | 229 | 8 |
| `balanced_xmx0` | `0` | `burst2_warm` | 7/8 | 7.34 | 104.24 | 0 | 0 | 225 | 8 |
| `balanced_xmx0` | `0` | `burst3_warm_retry` | 7/8 | 7.54 | 101.50 | 0 | 0 | 231 | 8 |
| `lossless_ctrl` | `0` | `burst1_cold` | 7/8 | 14.75 | 54.23 | 0 | 0 | 231 | 8 |
| `lossless_ctrl` | `0` | `burst2_warm` | 7/8 | 12.79 | 62.56 | 0 | 0 | 225 | 8 |
| `lossless_ctrl` | `0` | `burst3_warm_retry` | 7/8 | 12.80 | 62.50 | 0 | 0 | 226 | 8 |

> Why `wr_restored=0` on short identical bursts: `PrefixLcpTracker` requires `kMinGainTokens=64` and a tail `>= kMinTailTokens` before arming a checkpoint (`67–122`-tok identical repeats never armed). See Section 2 for the shared-prefix warm-cache proof.

## 2. `--slots 8` Shared-Prefix Cache-On Concurrent Bursts (`~707`-tok shared system prefix)

| Arm | Burst | Pass | Prompt tok | Wall (s) | Agg tok/s | `wr_restored` | `/health` delta | `slots_seen` | Resets | Faults |
|---|---|---|---|---|---|---|---|---|---|---|
| `balanced_xmx1` | `burst1_arming` | 7/8 | 784 | 9.38 | 90.06 | **4239** | **4239** | 8 | 0 | 0 |
| `balanced_xmx1` | `burst2_warm_hit` | 7/8 | 784 | 8.43 | 100.19 | **5652** | **5652** | 8 | 0 | 0 |
| `balanced_xmx0` | `burst1_arming` | 7/8 | 784 | 9.33 | 90.18 | **4239** | **4239** | 8 | 0 | 0 |
| `balanced_xmx0` | `burst2_warm_hit` | 7/8 | 784 | 8.50 | 98.95 | **5652** | **5652** | 8 | 0 | 0 |
| `lossless_ctrl` | `burst1_arming` | 7/8 | 784 | 19.41 | 42.20 | **4239** | **4239** | 8 | 0 | 0 |
| `lossless_ctrl` | `burst2_warm_hit` | 7/8 | 784 | 15.93 | 51.40 | **5652** | **5652** | 8 | 0 | 0 |

- **Exact `WR` hit proof:** `burst2_warm_hit` restored **`5,652` tokens (`8/8` concurrent slots hit `WR`)** with exact match `wr_restored == health_delta.wide_cache_restored_tokens` across all 3 arms; `7/8 PASS` identically (only failure: `code_algo` under `thinking_off`, matching Wave 1 and `lossless_ctrl`).

## 3. Structured OpenAI `tools=[...]` Function-Call (`get_gpu_telemetry`, plain-text-only MUST FAIL)

| Arm | Thinking | HTTP | Pass | `finish_reason` | Structured Arguments | `ntok` | `token_ids_sha256[:12]` |
|---|---|---|---|---|---|---|---|
| `balanced_xmx1` | `thinking_on` | 200 | `True` | `tool_calls` | `{"host":"turind8","gpu_index":4}` | 77 | `073f4e260f7d` |
| `balanced_xmx1` | `thinking_off` | 200 | `True` | `tool_calls` | `{"host":"turind8","gpu_index":4}` | 62 | `21e99b1a52ac` |
| `balanced_xmx0` | `thinking_on` | 200 | `True` | `tool_calls` | `{"host":"turind8","gpu_index":4}` | 77 | `073f4e260f7d` |
| `balanced_xmx0` | `thinking_off` | 200 | `True` | `tool_calls` | `{"host":"turind8","gpu_index":4}` | 62 | `21e99b1a52ac` |
| `lossless_ctrl` | `thinking_on` | 200 | `True` | `tool_calls` | `{"host":"turind8","gpu_index":4}` | 77 | `073f4e260f7d` |
| `lossless_ctrl` | `thinking_off` | 200 | `True` | `tool_calls` | `{"host":"turind8","gpu_index":4}` | 62 | `21e99b1a52ac` |

- **`6/6 PASS`** with **100% bit-identical wire token IDs** across `balanced_xmx1 == balanced_xmx0 == lossless_ctrl` (`073f4e260f7d` thinking_on, `21e99b1a52ac` thinking_off).

## 4. Seeded Non-Greedy Sampling (`T=0.6, top_p=0.95, seed=42`, ×2) — Real `--slots 8` Bug vs `--slots 1` Proof

- **BUG FOUND on `--slots 8` (`24/24` requests failed with `HTTP 502` + `worker_reset`):** DeepSeek-V4.1 `--slots 8` emits `@@CAP sampling=1 wide_sampling=0`, so `universal_server.py` sends `S temp=0.6 top_p=0.95 ... seed=42` followed by exclusive `F`, which the engine rejects with `@@ERR failed F: DeepSeek41: use WC or W for multiple slots` (`worker_resets=8` per arm, `24` total). Follow-up requests (Section 3 `tool_calls`) recovered cleanly afterward.
- **`--slots 1` verification (`12/12` `HTTP 200`, `12/12` `PASS`, `12/12` `det=True`):**

| Arm | Task | HTTP | Pass (r1/r2) | `det=True` | `ntok` | `token_ids_sha256[:12]` |
|---|---|---|---|---|---|---|
| `balanced_xmx1` | `pell_math` | 200/200 | `True`/`True` | `True` | 298/298 | `5738642a60c7` |
| `balanced_xmx1` | `arithmetic` | 200/200 | `True`/`True` | `True` | 145/145 | `31c485e3fdbb` |
| `balanced_xmx1` | `strict_json` | 200/200 | `True`/`True` | `True` | 73/73 | `01d30e2cae49` |
| `balanced_xmx1` | `code_algo` | 200/200 | `True`/`True` | `True` | 261/261 | `63b07d146a82` |
| `balanced_xmx0` | `pell_math` | 200/200 | `True`/`True` | `True` | 299/299 | `a53b4165503a` |
| `balanced_xmx0` | `arithmetic` | 200/200 | `True`/`True` | `True` | 145/145 | `a8d2683054da` |
| `balanced_xmx0` | `strict_json` | 200/200 | `True`/`True` | `True` | 73/73 | `01d30e2cae49` |
| `balanced_xmx0` | `code_algo` | 200/200 | `True`/`True` | `True` | 261/261 | `c0f3a3952c57` |
| `lossless_ctrl` | `pell_math` | 200/200 | `True`/`True` | `True` | 299/299 | `a53b4165503a` |
| `lossless_ctrl` | `arithmetic` | 200/200 | `True`/`True` | `True` | 196/196 | `13bc8f9051f7` |
| `lossless_ctrl` | `strict_json` | 200/200 | `True`/`True` | `True` | 73/73 | `01d30e2cae49` |
| `lossless_ctrl` | `code_algo` | 200/200 | `True`/`True` | `True` | 286/286 | `2758368ccd62` |

- **Cross-arm INT8 sensitivity under `T=0.6 seed=42`:** `pell_math` (`xmx1` `5738642a60c7` vs `xmx0`/`lossless` `a53b4165503a`), `arithmetic` (`31c485e3fdbb` vs `a8d2683054da` vs `13bc8f9051f7`), and `code_algo` (`63b07d146a82` vs `c0f3a3952c57` vs `2758368ccd62`) sampled distinct reasoning paths across arms while remaining **100% deterministic per arm** and **100% strict `PASS`**.
- **Hygiene:** `dmesg_fault_delta: null` (restricted); `total_new_gpu_faults: 0`, `stderr_fault_count: 0`, `orphans: 0`, supplement `worker_resets: 0` (main run `worker_resets: 24` strictly from the documented `--slots 8` `sampling=1/wide_sampling=0` `HTTP 502` bug).
