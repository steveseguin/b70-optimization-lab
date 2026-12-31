# DeepSeek-V4.1 6x B70 EP6 — FP4 KV + DSpark Sustained 320-Token Decode (64K / 126K / 252K) & Managed HTTP SSE (TurinD8)

- **Wave:** `b70-dsv41-ep6-fp4-dspark-sustained-252k-turind8`
- **Host:** `steve-TURIND8-2L2T` (`6x Intel Arc Pro B70 32 GiB BMG-G31`, AMD EPYC 9015 8-core, `15 GiB` RAM)
- **Engine:** `b70_engine` (`sha256=19b0c3d90312...`, zero compile, base commit `aca49b9835`)
- **Draft Assets (disclosed):**
  - Part 1 (pipe mode): `dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf` (`7,976,914,912` B)
  - Part 2 (`cli/b70 serve` auto-discovered): `DeepSeek-V4.1-Flash-1214-DSpark.gguf` (`8,506,279,680` B)
- **Headline Result:** **3/3 full `320`-token `100%` bit-exact parity** (`s5 == s0`) across occupied `64K`, `126K`, and `252K` (`3.57x`, `3.57x`, `3.18x`, `0` empty drafts, `0` nonfinite rejects), **plus** managed `cli/b70 serve --kv fp4` auto-DSpark HTTP SSE streaming at **`114.36 tok/s`** (`293t` code + `POLICY_SUM=4145`) and **`PASS`** DSML `tool_calls` at `~64K`.

## Part 1 — Sustained 320-Token Decode (`6x B70 EP6 --kv fp4`, Balanced, `B70_PROF=0`, `B70_HOST_CACHE=0`)

| Tier (`ctx`) | Prompt Toks | Gen Toks | `s0` PF (t/s) | `s0` Dec (t/s) | `s5` Dec (t/s) | Speedup | DSpark Steps | Drafted / Accepted (%) | Tok/Step | Empty / Reject | Raw IDs Parity (`s5 == s0`) | Active Constants & Decoys |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| `64k` (`65536`) | `64,000` | `320` | `3,509.00` | `34.85` | **`124.40`** | **`3.57x`** | `59` | `315 / 260 (82.5%)` | `5.41` | `0 / 0` | `100%` (`sha=f577a63b8904`) | PASS; decoys=`0` |
| `126k` (`131072`) | `126,000` | `320` | `3,432.33` | `32.96` | **`117.68`** | **`3.57x`** | `57` | `304 / 262 (86.2%)` | `5.60` | `0 / 0` | `100%` (`sha=13cf1e1ae781`) | ACTIVE 4/4 (hit max_tokens=320 mid-class); decoys=`0` |
| `252k` (`262144`) | `252,000` | `320` | `3,189.31` | `29.70` | **`94.37`** | **`3.18x`** | `59` | `322 / 259 (80.4%)` | `5.39` | `0 / 0` | `100%` (`sha=994abab18003`) | ACTIVE 4/4 (hit max_tokens=320 mid-class); decoys=`0` |

> **Transparency note on `max_tokens=320`:** All three tiers extracted the exact class name and all 4 `[ACTIVE]` constants with `0` `[DEPRECATED]` decoys (`3/3` `active_constants_exact=True`). `sust_64k` reached `assert` (`strict_rubric_pass=True`, `saw_eos=False`), while `sust_126k` (`class CircuitBreaker`: `7, 42, 3, 180`) and `sust_252k` (`class ShardAllocator`: `6, 32, 4, 16`) reached the `max_tokens=320` cap mid-class before emitting `assert`/`VERIFIED_CHECKSUM` (`saw_eos=False`). Full raw `generated_ids`, SHA-256 digests, and decoded texts are preserved in the companion JSON.

### Part 1 Per-Arm VRAM (`fdinfo`) & Host `MemAvailable`

| Arm | `fdinfo` Ready (`r0..r5` GiB) | Total GiB | `MemAvailable` before / ready / min / after (MiB) | Elapsed (s) |
|---|---|---:|---|---:|
| `ep6_64k_fp4_s0` | `r0=26.791, r1=26.249, r2=26.430, r3=26.597, r4=26.395, r5=26.814` | `159.276` | `6511.3 / 3528.0 / 1087.7 / 6460.3` | `71.3` |
| `ep6_64k_fp4_s5` | `r0=28.049, r1=27.506, r2=27.635, r3=27.802, r4=27.600, r5=28.661` | `167.253` | `6460.3 / 3823.1 / 2263.1 / 7697.1` | `67.7` |
| `ep6_126k_fp4_s0` | `r0=26.802, r1=26.260, r2=26.441, r3=26.618, r4=26.417, r5=26.835` | `159.373` | `7698.3 / 5665.6 / 3341.1 / 8653.9` | `90.0` |
| `ep6_126k_fp4_s5` | `r0=28.060, r1=27.517, r2=27.646, r3=27.823, r4=27.622, r5=28.682` | `167.350` | `8660.0 / 4990.4 / 3369.4 / 8640.0` | `84.2` |
| `ep6_252k_fp4_s0` | `r0=26.824, r1=26.281, r2=26.462, r3=26.662, r4=26.460, r5=26.879` | `159.568` | `8147.1 / 4153.9 / 2204.9 / 7684.4` | `133.6` |
| `ep6_252k_fp4_s5` | `r0=28.081, r1=27.539, r2=27.667, r3=27.867, r4=27.666, r5=28.726` | `167.546` | `7693.8 / 4858.3 / 3180.5 / 8839.2` | `127.8` |

## Part 2 — Managed `cli/b70 serve` Interactive Long-Context HTTP SSE Proof (`--slots 1 --ctx 131072 --kv fp4 --tool-dialect deepseek_dsml`)

### Auto-DSpark Plan & `/health` Verification
- **`cli/b70 plan`:** `rc=0`, `spec5=True`, `kv_fp4=True`, `dspark_auto_enabled=True`, draft=`DeepSeek-V4.1-Flash-1214-DSpark.gguf`.
- **`/health` ready:** `status=ready`, `version=0.5.0-arcane`, `kv=fp4`, `effective_kv=fp4`, `spec=dspark`, `observed_spec_kind=dspark`, `observed_spec_depth=5`, `slots=1`, `tool_dialect=deepseek_dsml`.
- **Process stability:** `same_engine_pid=True`, `resets=0->0`, `orphans=0`.
- **`fdinfo` VRAM (`r0..r5` GiB):** ready `r0=28.058, r1=27.516, r2=27.645, r3=27.822, r4=27.621, r5=29.748` (`168.410` GiB); post `r0=28.108, r1=27.565, r2=27.694, r3=27.872, r4=27.662, r5=29.773` (`168.674` GiB).
- **`MemAvailable` (MiB):** before `4319.9`, ready `877.2`, min `751.8`, after `6617.1`.

### Occupied ~64K HTTP SSE Streaming Requests

| Request | HTTP | Prompt Toks | Comp Toks | SSE `ttft_ms` | Decode Span (ms) | Total (ms) | Sustained Decode (t/s) | `finish_reason` | Verdict |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| `sse_64k_code` (`thinking=false`, `max_tokens=512`) | `200` | `63,317` | `293` | `18433.71` | `2553.33` | `20987.03` | **`114.36`** (`114.75` incl. 1st) | `stop` | **Functional PASS** (`class ExponentialBackoff`, 3 `assert`s, `POLICY_SUM=4145`; raw substring check saw `9999` inside `(deprecated 9999/99 ignored)`) |
| `sse_64k_tool` (DSML `tools`) | `200` | `64,498` | `123` | `17855.78` | `912.86` | `18768.64` | N/A (tool call) | `tool_calls` | **PASS** (`create_ticket`, `service=arc-kv-router-06`, `priority=P1`, `summary=fp4 kv cache stall on shard r3`, decoys=`0`) |

> **Side-note (default thinking-mode SSE observations):** Two earlier managed SSE runs without `thinking: false` also completed cleanly with `0` resets and `sse_64k_tool` `PASS` both times (`ttft=17,832.21 ms` and `17,866.43 ms`), while `sse_64k_code` stayed inside `<think>` `reasoning_content`: `max_tokens=320` (`88.05 tok/s`, already extracted `125, 4000, 5, 15, Sum=4145`) and `max_tokens=1024` (`83.33 tok/s`, `fin=length`).

## Hygiene
- Engine orphans after exit: `0` (`NO_ENGINE_PROCS`).
- Local optimization lab dirty files: `0` (pushed strictly via clean temporary sparse clone).
- `journalctl -k --after-cursor` fault delta: `0` (baseline `14`, cursor unchanged).
- `dmesg_fault_delta`: `null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`, constant-rejecting round-trip parse); zero absolute user or mount path substrings in `.json` or `.md`.
