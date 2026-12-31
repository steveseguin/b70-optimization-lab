# DeepSeek-V4.1 `6× B70 EP6` `64`-Slot Un-Staggered `Barrier(64)` Managed CLI Qualification (`TurinD8`)

- **Wave:** `b70-dsv41-64burst-managed-turind8`
- **Host:** `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70 32 GiB`, `15 GiB` RAM)
- **CLI Checkout / Fix:** `origin/main` @ `c5cec40faa` (includes Wave DE `7fef75fe37`: `daemon.py:1342` `request_queue_size = 256`)
- **Binary / Model:** `b70_engine` (`19b0c3d90312`), `DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS` + `MXFP8` Engram
- **Command:** `cli/b70 serve <model> --engine arcane/build/b70_engine --ple <ple> --cards 0,1,2,3,4,5 --slots 64 --ctx 16384 --quality balanced --kv fp4 --tool-dialect deepseek_dsml --allow-unauthenticated -y` (`B70_HOST_CACHE_MB=1024`, `B70_PROF=0`)
- **Verdict:** **`PASS` — True `0 ms`-stagger `threading.Barrier(65)` simultaneous `64`-thread burst clears `64/64 HTTP 200 | 64/64 EOS/TC | 64/64 PASS` through actual `cli/b70 serve` (`b70d`) with `0` `ConnectionResetError`, `0` other errors, `0` worker resets, `wall=24.535s`, `266.84 tok/s` finished-answer goodput (`+37.4%` over prior `32`-slot `f16` `194.18 t/s`), `max_batch_seen=63`, `wide_cache_restored_tokens=72235` (`92.7%`), `same_engine_pid=True`, `0` orphans, `DIFF=0`!**

## 1. CLI Plan & `/health` Assertions

| Check | Observed | Status |
|---|---|---|
| `cli/b70 plan` `rc` | `0` | **`PASS`** |
| DSpark auto-suppressed | `plan_has_draft_or_spec=False`, `/health spec=none` | **`PASS`** |
| `/health status` / `replica_status[0].ready` | `ready` / `True` (`45.27s`) | **`PASS`** |
| `slots` / `max_concurrent_generations` | `64` / `64` | **`PASS`** |
| `kv` / `tool_dialect` | `fp4` / `deepseek_dsml` | **`PASS`** |
| `replica_status[0].wide_cache` | `True` | **`PASS`** |
| `client_capabilities.sampling` | `False` | **`PASS`** |

## 2. Un-Staggered `0 ms` `Barrier(64)` Burst Results (`24` Math + `20` JSON + `20` DSML `tool_calls`)

| Metric | Value |
|---|---|
| `HTTP 200` / Clean Finish / `PASS` | **`64/64` / `64/64` / `64/64`** |
| `ConnectionResetError` / Other Errors | **`0` / `0`** |
| Burst Wall (`s` / `ms`) | **`24.535 s`** (`24535.0 ms`) |
| Total `pt` / `ct` | `77950` / `6547` |
| Finished-Answer Goodput | **`266.84 tok/s`** |
| `max_batch_seen` / `wide_steps` / `wide_tokens` | **`63`** / `503` / `12262` |
| `wide_cache_restored_tokens` | **`72235`** (**`92.7%`** of prompt tokens) |
| Post-burst `active_slots` / `worker_resets` / `same_engine_pid` | **`0` / `0` / `True`** (`[1275548]`) |
| Live `fdinfo` VRAM Ready `r0..r5` (Total) | `27.04/26.48/26.66/26.99/26.76/27.24` (**`161.157 GiB`**) |
| Live `fdinfo` VRAM Peak `r0..r5` (Total) | `27.09/26.54/26.72/27.05/26.80/27.28` (**`161.482 GiB`**) |
| Host RSS (`b70_engine` / `universal_server.py`) | `347.3 MiB` / `77.5 MiB` |
| `MemAvailable` Before → Ready → Min → After (MiB) | `5698 → 2346 → 1170 → 7515` |

### Per-Category Breakdown (`max_tokens=384, temperature=0`)

| Kind | `PASS` | `pt` | `ct` | Mean Latency (ms) | Max Latency (ms) |
|---|---|---|---|---|---|
| `math` | **`24/24`** | `26046` | `1545` | 12054.4 | 15185.5 |
| `json` | **`20/20`** | `23100` | `1398` | 11940.0 | 13815.5 |
| `tool` | **`20/20`** | `28804` | `3604` | 17543.6 | 24522.7 |

## Hygiene & Verification

- **`journalctl -k --after-cursor`:** `PRE/POST DIFF=0` (baseline fault count `14`, cursor `s=6bd30a0fa64c403f890aac797e458158;i=7bd14d;b=b687bd06aa244071a66781c6ee32399a;m=16445069b4;t=663de5b91d68d;x=4c9f37bbb965b37e`)
- **`dmesg_fault_delta`:** `null` (restricted: `Operation not permitted`)
- **Orphan processes:** `0`; **Local lab repo:** clean & untouched (`0` modified files); `0` engine/CLI/server edits; `0` C++ compiles
- **JSON validation:** strict RFC 8259 (`allow_nan=False`, constant-rejecting parse); zero absolute user or mount path substrings in `.json` and `.md`
