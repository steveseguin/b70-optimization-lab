# DeepSeek-V4.1 #672 / #684 Managed CLI 32-Slot Mixed Goodput & Abort Recovery Proof (`6× B70 EP6`)

- **Wave:** `b70-672-684-managed-multislot-turind8`
- **Host:** `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70 32 GiB BMG-G31`, AMD EPYC 9015 8-core, `15 GiB` RAM, `36 GiB` swap)
- **Binary:** `arcane/build/b70_engine` (SHA-256 `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b`, source `dfe0b2a829`, base results `80892374`)
- **Launch:** actual managed **`cli/b70 serve --slots 32 --ctx 8192 --quality balanced --kv f16 --tool-dialect deepseek_dsml`** (`B70_HOST_CACHE_MB=1024`, `B70_PROF=0`, zero engine/server/CLI edits)
- **Verdict:** **`PASS` — `32/32 HTTP 200`, `32/32 EOS`, `32/32 PASS` (`12/12` math, `10/10` JSON, `10/10` DSML `tool_calls`), `194.18 tok/s` finished-answer goodput (`208.85 tok/s` wire-tap run, `peak B=29 @ 600.29 tok/s`), `33,840–34,881` `WR` prefix-cache restored tokens (`86.8–89.5%`), and `100%` bit-exact same-PID post-abort parity (`first_diff_idx=None`, `0` resets, `0 @@ERR`, `DIFF=0`).**

## 1. Managed CLI Planner & Honest `/health` Verification (`cli/b70 serve`)

- **Auto-DSpark suppression:** `WARNING: Multi-slot DeepSeek-V4.1 (--slots 32) runs the plain target (auto-DSpark disabled; DSpark requires --slots 1).`
- **Planner output:** `6xB70 Xe2 native (cards 0,1,2,3,4,5, EP=6, deepseek41, kv=f16, slots=32)` — plumbs `--tool-dialect deepseek_dsml`, `--slots 32`, `--ctx 8192`, `--mode balanced`, `--kv f16`, `--native-tokenizer-helper`.
- **`/health` assertions (ALL `PASS`):** `tool_dialect="deepseek_dsml"`, `spec="none"`, `slots=32`, `max_concurrent_generations=32`, `wide_cache=true`, `client_capabilities.sampling=false`, `client_capabilities.json_schema=false`, `kv="f16"`, `mode="balanced"`, `max_context=8192`.
- **Wrapper safety gate:** `b70 plan --engine <wire_tap_wrapper>` cleanly refuses (`never inferring native support from wrapper alone`), so Run 2 executes the exact planned `universal_server.py` command with wire tap for raw token IDs & `WR` wire counts.

## 2. 32-Slot Mixed Completed-Answer Goodput Burst (`max_tokens=384`, `B70_HOST_CACHE_MB=1024`)

| Metric | Run 1: Managed `cli/b70 serve` | Run 2: Planned `universal_server.py` + Wire Tap |
|---|---|---|
| **HTTP 200 / EOS (`stop`/`tool_calls`) / Graded Pass** | **`32/32` / `32/32` / `32/32`** | **`32/32` / `32/32` / `32/32`** |
| **Category breakdown (math / json / DSML tool)** | **`12/12` / `10/10` / `10/10`** | **`12/12` / `10/10` / `10/10`** |
| **Burst wall time** | `15285.13 ms` (`15.29 s`) | `14574.76 ms` (`14.57 s`) |
| **Prompt / Output tokens** | `38,975` / `2,968` | `38,975` / `3,044` |
| **Finished-answer goodput** | **`194.18 tok/s`** | **`208.85 tok/s`** |
| **Aggregate decode (`WN`) / peak batch** | `max_batch_seen=32` | **`181.48 tok/s` (`peak B=29 @ 600.29 tok/s`)** |
| **`WR` prefix-cache restored (burst)** | **`33,840`** (`86.8%`) | **`34,881`** (`89.5%`; total incl. 3 follow-ups `38,037`, `33/36` hits) |
| **Latency `p50 / p95 / max`** | `8.84s / 14.14s / 15.27s` | `7.96s / 13.36s / 14.57s` |
| **`worker_resets` / `@@ERR` / orphans** | `0` / — / `0` | `0` / `0` / `0` |

### Live DRM `fdinfo` Per-Rank VRAM Residency (Run 2 `b70_engine`, GiB)

| Rank | Ready (GiB) | Peak During 32-Slot Burst (GiB) | Post-Burst (GiB) | Delta (GiB) |
|---|---|---|---|---|
| `r0` | 26.969 | 27.027 | 27.027 | `+0.058` |
| `r1` | 26.419 | 26.477 | 26.477 | `+0.058` |
| `r2` | 26.600 | 26.658 | 26.658 | `+0.058` |
| `r3` | 26.920 | 26.978 | 26.978 | `+0.058` |
| `r4` | 26.703 | 26.749 | 26.749 | `+0.046` |
| `r5` | 27.149 | 27.196 | 27.196 | `+0.047` |

## 3. Cache-On Mid-Flight TCP RST Abort & Same-PID Recovery/Parity (`B70_HOST_CACHE_MB=1024`)

| Check | Run 1: Managed `cli/b70 serve` | Run 2: Planned `universal_server.py` + Wire Tap |
|---|---|---|
| **TCP RST mid-flight (`SO_LINGER(1,0)`)** | `751.70 ms` | `750.95 ms` |
| **Same `b70_engine` PID survived** | **`True`** (`1137848 -> 1137848`) | **`True`** (`1139495 -> 1139495`) |
| **`worker_resets` / `in_flight` / `active_slots` after** | `0 / 0 / 0` | `0 / 0 / 0` |
| **`post_1` parity vs pre-abort baseline** | **`content` + `reasoning_content` + `ct=127` exact** | **`100%` BIT-EXACT raw IDs (`first_diff_idx=None`, `sha=5d7591f94f60`)** |
| **`post_2` fresh follow-up (`493`)** | **`HTTP 200`, `PASS`** | **`HTTP 200`, `PASS` (`sha=569309f7db62`)** |

## Sample DSML Tool-Call Parse Verification (`10/10 PASS`, Run 1 Managed CLI)

| Req ID | Finish | Parsed Tool Name | Parsed Arguments | Elapsed (ms) | Pass |
|---|---|---|---|---|---|
| `t00` | `tool_calls` | `lookup_metric` | `{"cluster":"prod-east-1","metric":"p99_latency_ms"}` | 15271 | `True` |
| `t01` | `tool_calls` | `lookup_metric` | `{"cluster":"prod-west-2","metric":"gpu_util_pct"}` | 14982 | `True` |
| `t02` | `tool_calls` | `lookup_metric` | `{"cluster":"core-eu-1","metric":"error_rate_5m"}` | 13702 | `True` |
| `t03` | `tool_calls` | `lookup_metric` | `{"cluster":"edge-ap-1","metric":"queue_depth"}` | 13035 | `True` |
| `t04` | `tool_calls` | `lookup_metric` | `{"cluster":"data-east-2","metric":"nvme_iops"}` | 14140 | `True` |
| `t05` | `tool_calls` | `create_ticket` | `{"service":"edge-proxy","priority":"P1","summary":"TLS cert expired"}` | 10836 | `True` |
| `t06` | `tool_calls` | `create_ticket` | `{"service":"ledger-db","priority":"P2","summary":"WAL fsync stall"}` | 10698 | `True` |
| `t07` | `tool_calls` | `create_ticket` | `{"service":"auth-sso","priority":"P1","summary":"JWKS timeout"}` | 10803 | `True` |
| `t08` | `tool_calls` | `create_ticket` | `{"service":"billing-q","priority":"P3","summary":"Consumer lag"}` | 10550 | `True` |
| `t09` | `tool_calls` | `create_ticket` | `{"service":"orders-v3","priority":"P2","summary":"TX deadlock"}` | 10466 | `True` |

## Hygiene & Verification

- **`journalctl -k --after-cursor`:** `PRE/POST DIFF=0` (baseline fault count `14`, cursor `s=6bd30a0fa64c403f890aac797e458158;i=7bd14d;b=b687bd06aa244071a66781c6ee32399a;m=16445069b4;t=663de5b91d68d;x=4c9f37bbb965b37e`)
- **`dmesg_fault_delta`:** `null` (restricted: `Operation not permitted`)
- **Orphan processes:** `0` (`b70_engine` / `universal_server.py` / `cli/b70`)
- **Local lab repo:** clean & untouched (`0` modified files); `0` engine/server/CLI edits; `0` C++ compiles
- **JSON validation:** strict RFC 8259 (`allow_nan=False`, no `NaN`/`Infinity`); full raw token IDs for all 32 burst slots + all 3 abort/recovery probes recorded in JSON; zero absolute user/mount path substrings in `.json` and `.md`
