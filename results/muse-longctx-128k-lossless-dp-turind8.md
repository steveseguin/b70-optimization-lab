# Muse Glimmer 1.5 Occupied `64K`/`122K` + Lossless Parity + `6×` DP Long-Context Anchor (`TurinD8`)

- **Wave:** `b70-muse-longctx-128k-lossless-turind8`
- **Anchor Label:** **Pre-`#580` `HD=128` baseline anchor** *(current binary `19b0c3d90312`; not yet using `#580` `HD=128` DPAS)*
- **Host:** `steve-TURIND8-2L2T` (Part 1: Card 4 `0000:a3:00.0`; Part 2: `6× B70` `0..5` + Card 4 Lossless check)
- **Model / KV:** `Muse-Glimmer-1.5-30B-INT4-Q4_K`, `--kv f16` (`B70_PROF=0`)
- **Verdict:** **`PASS` — Pre-`#580` `HD=128` baseline clean end-to-end: Card 4 `--ctx 131072` clears `4/4` needle evals (`63,424t` & `121,737t`), with `Balanced == Lossless` **`100%` BIT-EXACT** at `63,424t` (`365/365`, `sha=33936908d224`) and exact `content=True` at `121,737t` (`first_diff_idx=271`); managed `cli/b70 serve` `6× TP1 --ctx 65536 --slots 1` clears `6/6 HTTP 200 / PASS` across `216,295` occupied prompt tokens in `34.527s` (`6264.5` agg PF t/s, `0` conn/worker resets, `same_pids=True`), plus Card 4 Lossless managed HTTP `PASS` (`content_exact=True`), `0` orphans, `DIFF=0`!**

## 1. Part 1 — Card 4 `TP1` Occupied `64K` & `122K` (`--ctx 131072 --kv f16`, Pre-`#580` `HD=128` Anchor)

| Prompt (`pt`) | Mode | Needle (`fin`) | PF (ms / t/s) | Decode (ms / t/s) | `len` | SHA-12 | `fdinfo r4` Ready (GiB) |
|---|---|---|---|---|---|---|---|
| `n64k` (`63424`) | `balanced` | **`PASS`** (`stop`) | `43275.1` / **1465.6** | `10760.5` / **33.92** | `365` | `33936908d224` | `15.931` |
| `n64k` (`63424`) | `lossless` | **`PASS`** (`stop`) | `96987.1` / **653.94** | `14175.4` / **25.75** | `365` | `33936908d224` | `15.931` |
| `n124k` (`121737`) | `balanced` | **`PASS`** (`stop`) | `100342.4` / **1213.22** | `12731.1` / **31.73** | `404` | `236d35923945` | `15.931` |
| `n124k` (`121737`) | `lossless` | **`PASS`** (`stop`) | `208806.4` / **583.01** | `18529.0` / **20.67** | `383` | `fad6535c6fc0` | `15.931` |

### Part 1 `Balanced` vs `Lossless` Parity & Speedup

| Prompt (`pt`) | `Bal / Loss` PF | `Bal / Loss` Dec | Raw IDs Bit-Exact (`first_diff`) | Final `content` Exact | `reasoning` Exact | `Bal` / `Loss` SHA-12 |
|---|---|---|---|---|---|---|
| `n64k` (`63424`) | **`2.24×`** | **`1.32×`** | **`True`** (`None`) | `True` | `True` | `33936908d224` / `33936908d224` |
| `n124k` (`121737`) | **`2.08×`** | **`1.53×`** | **`False`** (`271`) | `True` | `False` | `236d35923945` / `fad6535c6fc0` |

## 2. Part 2 — Managed `cli/b70 serve` Occupied Long-Context `6×` DP (`--ctx 65536 --slots 1 --kv f16`)

- **Simultaneous `0 ms` `Barrier(7)` burst (`6× TP1` cards `0..5`, `B70_HOST_CACHE_MB=256`):** **`6/6 HTTP 200 | 6/6 PASS`**, `wall=34.527s`, `pt=216295` (`6264.5 agg PF t/s`), `ct=2272` (`65.8 agg dec t/s`), `conn_resets=0`, `worker_resets=0`, `same_engine_pids=True`.
- **VRAM & RAM (`6×` occupied):** `fdinfo` ready `15.129 GiB × 6 = 90.774 GiB` (peak `91.392 GiB`), per-replica RSS `210.1–213.2 MiB` (`srv=85.8 MiB`), `MemAvailable: 7999 → 6415 (min 5916) → 8009 MiB`.
- **Card 4 Managed Lossless HTTP Parity (`dp6_0`, `35854t`):** Lossless **`PASS`** (`wall=65700.55 ms`, `ct=394`) vs `dp6` Balanced **`PASS`** (`wall=31361.14 ms`, `ct=364`): **`content_exact=True`**, **`reasoning_exact=False`**.

### Per-Request Records (`part2_dp6` + `part2_loss1`)

| Run | Prompt | HTTP | `fin` | `pt` | `ct` | Elapsed (ms) | Needle `PASS` | `content` SHA-12 |
|---|---|---|---|---|---|---|---|---|
| `dp6_bal` | `dp6_0` | `200` | `stop` | `35854` | `364` | 31361.14 | **`True`** | `c1dca6e6b500` |
| `dp6_bal` | `dp6_1` | `200` | `stop` | `35986` | `358` | 32893.07 | **`True`** | `a882ac7ee8c4` |
| `dp6_bal` | `dp6_2` | `200` | `stop` | `36343` | `374` | 31053.4 | **`True`** | `b954e695bcfc` |
| `dp6_bal` | `dp6_3` | `200` | `stop` | `36265` | `386` | 33705.38 | **`True`** | `faf8ff825e80` |
| `dp6_bal` | `dp6_4` | `200` | `stop` | `35922` | `413` | 34525.86 | **`True`** | `e5329264d41e` |
| `dp6_bal` | `dp6_5` | `200` | `stop` | `35925` | `377` | 33216.23 | **`True`** | `723e4de2ccd3` |
| `card4_loss` | `dp6_0` | `200` | `stop` | `35854` | `394` | 65700.55 | **`True`** | `c1dca6e6b500` |

## Hygiene & Verification

- **`journalctl -k --after-cursor`:** `PRE/POST DIFF=0` (baseline fault count `14`, cursor `s=6bd30a0fa64c403f890aac797e458158;i=7bd14d;b=b687bd06aa244071a66781c6ee32399a;m=16445069b4;t=663de5b91d68d;x=4c9f37bbb965b37e`)
- **`dmesg_fault_delta`:** `null` (restricted: `Operation not permitted`)
- **Orphan processes:** `0`; **Local lab repo:** clean & untouched (`0` modified files); `0` engine/CLI/server edits; `0` C++ compiles
- **JSON validation:** strict RFC 8259 (`allow_nan=False`, constant-rejecting parse); full raw token ID arrays + SHA-256 saved for Part 1; zero absolute user or mount path substrings in `.json` and `.md`
