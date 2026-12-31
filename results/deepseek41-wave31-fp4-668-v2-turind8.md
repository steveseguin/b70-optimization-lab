# DeepSeek-V4.1-Flash `#668` v2 — Wave-31 `--kv fp4` Auditor Gates Closed (`6x B70 EP6`)

- **Verdict:** **`QUALIFIED_OPT_IN_KEEP_F16_DEFAULT`** (`--kv f16` remains default and mandatory in Lossless; `--kv fp4` explicitly opt-in for Balanced/Speed)
- **Host / GPU:** `steve-TURIND8-2L2T` — `6x Intel Arc Pro B70 32 GiB BMG-G31` (`EP6`, `0000:03/23/43/83/a3/e3:00.0`)
- **Timestamp (UTC):** `2026-12-30T18:41:14Z`
- **Repo HEAD (read-only sparse clone):** `c58aaaa829e2fecbe77ba78b605b75dd9dcf2068` (zero engine/server edits, zero C++ compiles)
- **Pinned Assets:**
  - Engine: `b70_engine (post-W75M5F dfe0b2a829)` — `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b`
  - DSpark Draft: `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` — `adb95a4eaf057dfbf5b7431e6479e56eaa83ca83af2587675de6d2f0d974c887`
  - Model Shard 1 (1 MiB prefix): `DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf` — `9200f0abe68dcf16222842c00d8a2b663f523801eb27f3abf2a2cb051212788d`
  - Engram (1 MiB prefix): `DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file` — `f6f573a53d29344808e226f89ed14dcca3fc1f7bd34f3b74fe4255ab63c0fd9b`

## Executive Summary

All remaining `#668` auditor gates passed **`100%`** across **`18` live `6x B70 EP6` loads** (`PRE/POST DIFF=0`, `0` orphans):

1. **Held-Out ABBA (`64K` / `126K` / `252K`, `--spec 5`):** **`20/20 PASS`** (`f16 -> fp4 -> fp4 -> f16`), **5/5 prompts 4-way bit-exact cross-mode (`f16 == fp4`)**, zero v1 needles reused, unique needle key per length + realistic decoys + 2 independent reasoning/extraction tasks, all clean `eos`, zero DSpark rejects.
2. **Matched `--spec 0` vs `--spec 5` (`64K` & `126K`):** **`8/8 PASS`** on the **exact identical `prompt_ids_sha256` & needle keys**, **4/4 prompts 4-way bit-exact (`spec=0 == spec=5` and `f16 == fp4`)**.
3. **Populated `512K` Probe (`--ctx 524288 --kv fp4 --spec 0`):** **`PASS` at `504,000` actual populated tokens** (`ZEPHYR-6052-M9`, `eos=True`, `sha=9e57d7f322c1`, `2,754.33 t/s` prefill, `20.58 t/s` decode, `loaded=159.45 GiB`, `min_free=4.885 GiB`).
4. **Multi-Slot HTTP Smoke (`universal_server.py --kv fp4 --slots 4 --mode balanced --ctx 65536`):** **`4/4 HTTP 200 PASS`** (`1.66–2.19 s`, `worker_resets=0`, `0` `@@ERR`), all 4 per-slot raw FULL generated token IDs reconstructed from wire tap (`WN` / `@@WOK`) including trailing `EOS=1` matching `usage.completion_tokens + 1` 1:1. CLI `--mode lossless --kv fp4` fails closed (`rc=2`).

## 1. Held-Out ABBA Long-Context Quality & Prefill Delta (`--spec 5`, `--mode balanced`)

| Prompt | Tokens | Expected Answer | `f16` | `fp4` | `f16` PF (t/s) | `fp4` PF (t/s) | `fp4 vs f16` | 4-Way Exact | `gen_sha256` |
|---|---:|---|---|---|---|---|---:|---|---|
| `needle_64k` | 64,000 | `VERDANT-9147-X3` | 2/2 | 2/2 | 3618.9 | 3501.5 | -3.25% | True | `faa0359d36df` |
| `task_64k_ledger` | 64,000 | `FINAL_SUM=1436` | 2/2 | 2/2 | 3761.8 | 3640.6 | -3.22% | True | `990a21f1f4ad` |
| `needle_128k` | 126,000 | `SAPPHIRE-4826-Q8` | 2/2 | 2/2 | 3552.3 | 3436.7 | -3.25% | True | `0d93079162f0` |
| `task_128k_audit` | 126,000 | `HIGHEST=CLUSTER-N2 TOTAL_MS=710` | 2/2 | 2/2 | 3626.9 | 3503.5 | -3.40% | True | `55d16a3bf37d` |
| `needle_256k` | 252,000 | `HELIOS-7395-K6` | 2/2 | 2/2 | 3309.8 | 3191.2 | -3.58% | True | `2adac7271bb6` |

- Zero v1 needles reused (excluded: `COBALT-5284-T2, KESTREL-8419-V7, ORBITAL-6751-R9, QUARTZ-3092-M4`). Exact `prompt_text_sha256`, `prompt_ids_sha256`, byte/token needle offsets, depth fractions, decoy lists, full raw `generated_ids`, decoded text, and DSpark stats are stored verbatim in the companion JSON.
- Note on `needle_256k` decode speed (`8` tokens, `2` verify steps): `fp4` drafted `9` tokens (`94.8–95.2 ms`, `84.0–84.4 t/s`, DSpark `66.7%`) vs `f16` drafting `10` tokens (`126.1–132.1 ms`, `60.6–63.5 t/s`, DSpark `60.0%`) for identical `8/8` output tokens (`sha=2adac7271bb6`).

## 2. Matched `--spec 0` vs `--spec 5` (Identical `prompt_ids_sha256` & Needles)

| Prompt | `prompt_ids_sha256` | Same Prompt | Same Gen | `f16` `min_free` s5/s0 (GiB) | `fp4` `min_free` s5/s0 (GiB) | `f16` Dec s5/s0 (t/s) | `fp4` Dec s5/s0 (t/s) |
|---|---|---|---|---:|---:|---:|---:|
| `needle_64k` | `18430e6045c7` | True | True | 3.134 / 4.981 | 3.190 / 5.016 | 86.3 / 25.0 | 82.8 / 26.5 |
| `task_64k_ledger` | `bf1258b00bde` | True | True | 3.134 / 4.981 | 3.190 / 5.016 | 69.4 / 34.2 | 75.8 / 35.4 |
| `needle_128k` | `8d8e5df794a1` | True | True | 3.055 / 4.903 | 3.168 / 5.005 | 58.4 / 27.8 | 58.4 / 27.1 |
| `task_128k_audit` | `1f905bc5a141` | True | True | 3.055 / 4.903 | 3.168 / 5.005 | 88.3 / 33.4 | 85.7 / 32.9 |

### Per-Rank `r0..r5` Ready (`free`) & Populated Post-Prefill (`fdinfo resident`) VRAM

- **`128k_f16_spec5` (ready `min_free=3.055 GiB`):** free `r0=3.691, r1=4.277, r2=4.148, r3=3.914, r4=4.116, r5=3.055`; post-PF `fdinfo` `r0=28.164, r1=27.622, r2=27.751, r3=27.985, r4=27.774, r5=28.835`
- **`128k_fp4_spec5` (ready `min_free=3.168 GiB`):** free `r0=3.747, r1=4.333, r2=4.205, r3=4.027, r4=4.228, r5=3.168`; post-PF `fdinfo` `r0=28.108, r1=27.566, r2=27.694, r3=27.872, r4=27.662, r5=28.722`
- **`128k_f16_spec0` (ready `min_free=4.903 GiB`):** free `r0=4.949, r1=5.534, r2=5.354, r3=5.12, r4=5.321, r5=4.903`; post-PF `fdinfo` `r0=26.907, r1=26.364, r2=26.545, r3=26.785, r4=26.575, r5=26.994`
- **`128k_fp4_spec0` (ready `min_free=5.005 GiB`):** free `r0=5.005, r1=5.591, r2=5.41, r3=5.232, r4=5.434, r5=5.015`; post-PF `fdinfo` `r0=26.851, r1=26.308, r2=26.489, r3=26.672, r4=26.462, r5=26.881`
- **`256k_f16_spec5` (ready `min_free=2.899 GiB`):** free `r0=3.613, r1=4.199, r2=4.07, r3=3.758, r4=3.959, r5=2.899`; post-PF `fdinfo` `r0=28.243, r1=27.700, r2=27.829, r3=28.141, r4=27.931, r5=28.992`
- **`256k_fp4_spec5` (ready `min_free=3.125 GiB`):** free `r0=3.726, r1=4.312, r2=4.183, r3=3.984, r4=4.185, r5=3.125`; post-PF `fdinfo` `r0=28.130, r1=27.587, r2=27.716, r3=27.915, r4=27.705, r5=28.766`
- **`512k_fp4_spec0` (ready `min_free=4.885 GiB`):** free `r0=4.94, r1=5.526, r2=5.345, r3=5.102, r4=5.303, r5=4.885`; post-PF `fdinfo` `r0=26.916, r1=26.374, r2=26.555, r3=26.797, r4=26.587, r5=27.012`

## 3. Populated `512K` Probe (`--ctx 524288 --kv fp4 --spec 0 --mode balanced`)

- **Tokens:** `504,000` actual populated tokens (`needle_512k` @ depth `0.4999`, decoys `ZEPHYR-6050-D1`, `BOREAL-6052-D2`).
- **Result:** **`PASS`** — `ans='ZEPHYR-6052-M9'`, `eos=True`, `gen=9` toks, `sha=9e57d7f322c1`.
- **Timing & VRAM:** `prefill=182,984.85 ms` (`2,754.33 t/s`), `decode=437.25 ms` (`20.58 t/s`), `loaded=159.45 GiB`, `min_free=4.885 GiB`.

## 4. Multi-Slot HTTP Smoke (`universal_server.py --kv fp4 --slots 4 --mode balanced --ctx 65536`)

- **`/health`:** `status=ready`, `kv=fp4`, `kv_layout=fp4`, `effective_kv=fp4`, `mode=balanced`, `slots=4`, `max_concurrent_generations=4`, `worker_resets=0`, `error_counts` all `0`.
- **CLI Lossless refusal:** `--mode lossless --kv fp4` exits `rc=2` (`ERROR: deepseek41 --kv fp4 is lossy and cannot run --mode lossless; use --mode balanced or speed`).
- **Wire tap:** `0` `@@ERR`; `VRAM=159.07 GiB` (`min_free=4.969 GiB`).

| Request | Slot | HTTP | Elapsed (ms) | Content | Completion Toks | `gen_sha256` | Pass |
|---|---|---:|---:|---|---:|---|---|
| `slot_math` | s0 | 200 | 1662.2 | `391` | 16 (+EOS=1) | `fdcb88e19cd2` | True |
| `slot_cap` | s1 | 200 | 1745.4 | `Tokyo` | 18 (+EOS=1) | `dcf701998e35` | True |
| `slot_code` | s2 | 200 | 1825.2 | `6` | 20 (+EOS=1) | `0b1dccfc93e4` | True |
| `slot_prime` | s3 | 200 | 2189.5 | `2,3,5,7` | 33 (+EOS=1) | `f06107b4690f` | True |

## Hygiene

- **RAM guardrail (`>= 3500 MiB` pre-launch):** lowest pre-launch `MemAvailable = 4224.7 MiB`; lowest sampled during active mmap/load = `1107.5 MiB` (`21+ GiB` swap free).
- **Kernel GPU faults (`journalctl -k --after-cursor`, broad case-insensitive regex):** `14 -> 14`, **`PRE/POST DIFF=0`**.
- **`dmesg_fault_delta`:** `null` (restricted: Operation not permitted).
- **Orphans:** `0` engine/server processes remaining.
- **Source repo:** clean and untouched (`0` modifications, `0` C++ compiles).
- **Forbidden host path leaks:** `0`.
