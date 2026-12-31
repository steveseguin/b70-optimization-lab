# DeepSeek-V4.1 `4× B70 EP4` Long-Context `fp4`-vs-`f16` Crossover & `16`-Slot `Barrier(17)` Burst (`TurinD8`)

- **Wave:** `b70-dsv41-ep4-longctx-16burst-turind8`
- **Host:** `steve-TURIND8-2L2T` (`4× B70 EP4` `0000:03:00.0,0000:23:00.0,0000:43:00.0,0000:83:00.0`, `128 GiB` VRAM / `15 GiB` RAM)
- **Binary / Model:** `b70_engine` (`19b0c3d90312`), `DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS` + `MXFP8` Engram (`B70_PROF=0`)
- **Verdict:** **`PASS` — Part 1 clears `6/6` needle evals (`126K`, `252K`, `504K`) with **`3/3` (`100%`) BIT-EXACT `f16 == fp4`** raw token IDs! `fp4` saves `+406.0 / +812.8 / +1,611.4 MiB` of Tier-0 expert VRAM (`+132 / +113 / +137` experts) at `126K / 252K / 504K` (matching theoretical `4,480 - 1,246 = 3,234 B/tok`!). Part 2 managed `cli/b70 serve --slots 16 --ctx 16384 --kv fp4 --tool-dialect deepseek_dsml` clears `16/16 HTTP 200 | 16/16 EOS/TC | 16/16 PASS` under true `0 ms` `Barrier(17)` (`conn_resets=0`, `worker_resets=0`, `maxB=16`, `WR=16,573 / 83.8%`, `goodput=41.21 t/s`), `0` orphans, `DIFF=0`!**

## 1. Part 1 — `4× B70 EP4` Occupied `126K` / `252K` / `504K` (`--mode balanced`, `--spec 0`, `B70_HOST_CACHE=0`)

| Context (`pt`) | `f16` PF / Dec (t/s) | `fp4` PF / Dec (t/s) | `f16` Tier-0 Exp (MiB) | `fp4` Tier-0 Exp (MiB) | `fp4` Extra VRAM (Theo) | Bit-Exact (`SHA-12`) | Needle |
|---|---|---|---|---|---|---|---|
| `126K` (`126000`) | 1518.22 / 29.83 | 2005.31 / 29.77 | `11627` (`112656`) | `11759` (`113062`) | **`+406.0 MiB`** (`+132` exp; theo `404.2`) | **`True`** (`0d93079162f0`) | **`PASS`** (`SAPPHIRE-4826-Q8`) |
| `252K` (`252000`) | 2009.08 / 26.42 | 1937.03 / 26.25 | `11676` (`112091`) | `11789` (`112904`) | **`+812.8 MiB`** (`+113` exp; theo `808.5`) | **`True`** (`2adac7271bb6`) | **`PASS`** (`HELIOS-7395-K6`) |
| `504K` (`504000`) | 1827.82 / 23.04 | 1744.66 / 23.25 | `11630` (`110972`) | `11767` (`112584`) | **`+1611.4 MiB`** (`+137` exp; theo `1617.0`) | **`True`** (`9e57d7f322c1`) | **`PASS`** (`ZEPHYR-6052-M9`) |

- **Per-rank `MemAvailable` & Tier-0 detail:**
  - `ep4_c128k_f16`: `Tier-0=2888/2871/2914/2954`, `streamed=944/961/918/877`, `tier1_host=349.5 MiB`, `MemAvailable=5508→3441(min 2210)→5511 MiB`
  - `ep4_c128k_fp4`: `Tier-0=2914/2912/2947/2986`, `streamed=918/920/885/846`, `tier1_host=351.2 MiB`, `MemAvailable=5511→4396(min 4019)→8043 MiB`
  - `ep4_c256k_f16`: `Tier-0=2903/2886/2926/2961`, `streamed=903/919/881/847`, `tier1_host=1372.1 MiB`, `MemAvailable=8068→5333(min 3066)→7256 MiB`
  - `ep4_c256k_fp4`: `Tier-0=2923/2918/2955/2993`, `streamed=891/897/859/824`, `tier1_host=1053.3 MiB`, `MemAvailable=7272→4491(min 3837)→8114 MiB`
  - `ep4_c512k_fp4`: `Tier-0=2922/2910/2950/2985`, `streamed=884/895/857/822`, `tier1_host=1393.6 MiB`, `MemAvailable=8107→5292(min 3403)→8016 MiB`
  - `ep4_c512k_f16_probe`: `Tier-0=2901/2874/2910/2945`, `streamed=906/932/898/864`, `tier1_host=1367.0 MiB`, `MemAvailable=8030→5087(min 3744)→8095 MiB`

*(Note: at `126K`, `ep4_c128k_f16` started under tighter host page-cache pressure `min 2,210 MiB` vs `fp4` `min 4,019 MiB`, explaining its `1,518.2` vs `2,005.3 t/s` prefill; at `252K` and `504K`, `f16` and `fp4` ran at similar `MemAvailable` and prefill speeds stayed within `±5%`.)*

## 2. Part 2 — Managed `cli/b70 serve` `4× B70 EP4` `16`-Slot `Barrier(17)` Burst

Command: `cli/b70 serve <model> --engine arcane/build/b70_engine --ple <ple> --cards 0,1,2,3 --slots 16 --ctx 16384 --quality balanced --kv fp4 --tool-dialect deepseek_dsml --allow-unauthenticated -y` (`B70_HOST_CACHE_MB=1024`, `B70_PROF=0`).

| Metric | Value |
|---|---|
| `HTTP 200` / Clean Finish / `PASS` | **`16/16` / `16/16` / `16/16`** |
| `ConnectionResetError` / `worker_resets` / `same_engine_pid` | **`0` / `0` / `True`** |
| Ready (s) / Burst Wall (s) | `37.22 s` / **`41.175 s`** |
| Total `pt` / `ct` / Goodput | `19784` / `1697` / **`41.21 tok/s`** |
| `max_batch_seen` / `wide_steps` / `wide_tokens` | **`16`** / `322` / `4908` |
| `wide_cache_restored_tokens` | **`16573`** (**`83.8%`** of prompt tokens) |
| Live `fdinfo` VRAM Ready / Peak `r0..r3` (GiB) | `30.85/30.90/30.89/30.94` / `30.92/30.97/30.96/30.99` *(cards `r4, r5 = 0.002`)* |
| `MemAvailable` Before → Ready → Min → After (MiB) | `8141 → 5174 → 3032 → 7576` |

| Kind | `PASS` | `pt` | `ct` | Mean Latency (ms) |
|---|---|---|---|---|
| `math` | **`6/6`** | `6516` | `388` | 23674.8 |
| `json` | **`4/4`** | `4621` | `284` | 24720.1 |
| `tool` | **`6/6`** | `8647` | `1025` | 34493.9 |

## Hygiene & Verification

- **`journalctl -k --after-cursor`:** `PRE/POST DIFF=0` (baseline fault count `14`, cursor `s=6bd30a0fa64c403f890aac797e458158;i=7bd14d;b=b687bd06aa244071a66781c6ee32399a;m=16445069b4;t=663de5b91d68d;x=4c9f37bbb965b37e`)
- **`dmesg_fault_delta`:** `null` (restricted: `Operation not permitted`)
- **Orphan processes:** `0`; **Local lab repo:** clean & untouched (`0` modified files); `0` engine/CLI/server edits; `0` C++ compiles
- **JSON validation:** strict RFC 8259 (`allow_nan=False`, constant-rejecting parse); full raw token ID arrays + SHA-256 saved for Part 1; zero absolute user or mount path substrings in `.json` and `.md`
