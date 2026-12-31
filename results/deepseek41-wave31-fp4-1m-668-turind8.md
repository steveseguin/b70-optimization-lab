# DeepSeek-V4.1-Flash `#668` / `#683` — Live Populated **1,000,000-Token** `--kv fp4` Proof (`6x B70 EP6`)

- **Verdict:** **`PASS_1M_POPULATED_EXACT_EOS`** (exact needle retrieval at **1,000,000 actual populated tokens** on `6x Intel Arc Pro B70 32 GiB`)
- **Host / GPU:** `steve-TURIND8-2L2T` — `6x Intel Arc Pro B70 32 GiB BMG-G31` (`EP6`, `0000:03/23/43/83/a3/e3:00.0`)
- **Timestamp (UTC):** `2026-12-30T18:53:50Z`
- **Repo HEAD:** `15034bb8dfd995ea58c1eb440003832027ca76e5` (zero engine/server edits, zero C++ compiles)
- **Pinned Assets:**
  - Engine: `b70_engine (post-W75M5F dfe0b2a829)` — `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b`
  - Model Shard 1 (1 MiB prefix): `DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf` — `9200f0abe68dcf16222842c00d8a2b663f523801eb27f3abf2a2cb051212788d`
  - Engram (1 MiB prefix): `DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file` — `f6f573a53d29344808e226f89ed14dcca3fc1f7bd34f3b74fe4255ab63c0fd9b`

## 1. Live Populated `1,000,000`-Token Retrieval (`--ctx 1048576 --kv fp4 --spec 0 --mode balanced`)

| Metric | Value |
|---|---|
| `actual_prompt_tokens` | **`1,000,000`** |
| `configured_ctx` / `actual_ctx` | `1,048,576` / `1,048,576` (zero clamping) |
| `prompt_ids_sha256` | `06b6a254d9a5527bd891776234d1afddb3a7d5d778dfbdfcfa236774219e2e6f` |
| `prompt_text_sha256` | `0515d8792bafa6a50027500de14257581f51522e6ccfd91e687840b41b465d5d` |
| Held-out target needle (depth `0.5000`) | **`POLARIS-8841-Z5`** (never used in v1/v2) |
| Decoys (`0.15` / `0.85` depth) | `POLARIS-8840-D1` (retired), `AURORA-8841-D2` (sandbox) |
| Retrieved answer | **`POLARIS-8841-Z5`** (`pass=True`, `saw_eos=True`, `decoy_leaks=[]`) |
| Generated tokens | `8` — `[87127, 2271, 2907, 15, 20398, 19, 22765, 23]` |
| `generated_ids_sha256` (`sha256_csv_ascii`) | `5c9e36d53bf90999e1c8938ea9b9f647d2f5b802d3047448da5beb8f4f89cf4b` |
| Prefill | **`449,660.13 ms`** (`449.66 s` = **`2,223.90 tok/s`**) |
| Decode | **`484.42 ms`** (**`16.51 tok/s`**) |
| Loaded VRAM (`@@READY`) | **`160.23 GiB`** (`min_free = 4.711 GiB`) |
| Per-rank `ready` free VRAM | `r0=4.853, r1=5.439, r2=5.258, r3=4.928, r4=5.13, r5=4.711` |
| Per-rank `fdinfo` ready resident (GiB) | `r0=26.953, r1=26.411, r2=26.591, r3=26.921, r4=26.720, r5=27.138` |
| Per-rank `fdinfo` post-prefill resident (GiB) | **`r0=27.004, r1=26.461, r2=26.642, r3=26.972, r4=26.762, r5=27.187`** |

## 2. `512K` & `1M` `f16` vs `fp4` Ready VRAM Crossover (`--spec 0`, `--mode balanced`)

| `configured_ctx` | `f16` Total (GiB) | `f16` `min_free` (GiB) | `fp4` Total (GiB) | `fp4` `min_free` (GiB) | `fp4` Total Saved | `fp4` `r5` Free Gain |
|---:|---:|---:|---:|---:|---:|---:|
| `524,288` (`512K`) | 161.48 | 4.434 | 159.45 | 4.885 | **`-2.03 GiB`** | **`+0.451 GiB`** |
| `1,048,576` (`1M`) | 164.29 | 3.809 | **160.23** | **4.711** | **`-4.06 GiB`** | **`+0.902 GiB`** |

- Both `f16` and `fp4` natively admit `ctx=1,048,576` at `--spec 0` on `6x B70 EP6`; `--kv fp4` doubles the savings from `512K` (`2.03 GiB`) to `1M` (**`4.06 GiB` total / `+0.902 GiB` on tightest rank `r5`**).
- `512K fp4` row cross-references `deepseek41-wave31-fp4-668-v2-turind8.json` (`15034bb8dfd9`, same binary & assets).

## Hygiene

- **RAM guardrail (`>= 3500 MiB` pre-launch):** `1M` before/min/after = **`6255.2 / 1475.1 / 7804.7 MiB`** (`ram_low_abort=False`, `21.9 GiB` swap free).
- **Kernel GPU faults (`journalctl -k --after-cursor`, broad case-insensitive regex):** `14 -> 14`, **`PRE/POST DIFF=0`**.
- **`dmesg_fault_delta`:** `null` (restricted: Operation not permitted).
- **Orphans:** `0` engine/server processes remaining.
- **Source repo:** clean and untouched (`0` modifications, `0` C++ compiles).
- **Forbidden host path leaks:** `0`.
