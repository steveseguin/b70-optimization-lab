# DeepSeek-V4.1-Flash-1214 — Wave-46 Speed-Mode MXFP8 Return Wire Qualification (`#705`)

- **Date:** `2026-12-30` (UTC)
- **Models:** `models: opus=n/a(zero-cpp-edit) kimi=n/a(stdlib-harness) astra=n/a(zero-cpp-edit) carbon=770a5050`
- **Host:** `6× Intel Arc Pro B70 32 GiB` (`BMG-G31`, `EP=6`, `30/30` P2P IPC, `166.69 GiB` VRAM)
- **Base Commit:** `35e405b128`
- **Binary SHA-256:** `d73b71dcce9e7def30531cb0d2a6556a92f4f1cf31f915826d0082772f445145` (dual-installed, zero C++ rebuilds)
- **Launch Args:** `--cards 0,1,2,3,4,5 --ctx 16384 --kv f16 --spec 5 --slots 1 --mode speed --speed-topk 5 --speed-delta 1.50 --serve`
- **Verdict:** **`QUALIFIED`** — Keep Balanced-family (Balanced + Speed) default-ON with zero C++ production edits; exact B70_DSV41_EP_MXFP8_COMBINE=0 rollback preserved.
- **Faults:** `10/10` fresh `6× B70 EP6` loads, **`TOTAL_NEW_GPU_FAULTS=0`** (`journal_ok=True`, `clean=True`)

## Summary
Qualified the inherited Speed-mode (`mode=2`, `balanced_mode_=true`) 1-byte split-plane OCP MXFP8/E8M0-32 EP6 return wire (`B70_DSV41_EP_MXFP8_COMBINE`, default ON for `M >= 128`, exact `=0` rollback to FP16). Speed keeps the Balanced-family contract with zero C++ production edits, preserving all existing `HostCacheKey` bit-`25` CI pins and cleanly isolating `Speed`, `Balanced`, and `Lossless` host-cache entries.

## Stage 1 — Same-Binary Fresh ABBA (`B70_HOST_CACHE_MB=0`, `banners_ok=4/4`)
| Prompt | `flag=0` (`a1 / a2` mean) | `flag=1` (`b1 / b2` mean) | Delta | Speedup | Determinism | Output SHA Comparison |
| --- | ---: | ---: | ---: | ---: | :---: | --- |
| `P2048` | `774.53 / 770.85` (`772.69 ms`) | `725.58 / 727.53` (`726.56 ms`) | `-46.13 ms` | **`+6.35%`** | `a1==a2, b1==b2` | a1==a2, b1==b2; shifted identical phrase + earlier EOS at tok 10 vs 32 |
| `P4096` | `1280.01 / 1277.16` (`1278.59 ms`) | `1204.74 / 1203.61` (`1204.17 ms`) | `-74.41 ms` | **`+6.18%`** | `a1==a2, b1==b2` | all 4/4 bit-exact |
| `P8192` | `2282.11 / 2286.55` (`2284.33 ms`) | `2163.84 / 2156.45` (`2160.14 ms`) | `-124.18 ms` | **`+5.75%`** | `a1==a2, b1==b2` | a1==a2, b1==b2; identical continuation without leading space tok 223 + earlier EOS at tok 17 vs 32 |

- **Mean per-length speedup:** **`+6.09%`** (sum `fed_ms`: `4335.61 → 4090.87 ms`).
- **`P4096` SHA:** `02867fc4147e` (all `4/4` bit-exact). **`P2048`:** `5e9b30fca326` (`f0`, `32` tok) vs `ac8eaebf1668` (`f1`, `10` tok). **`P8192`:** `12eba27a7409` (`f0`, `32` tok) vs `39bf9de588fa` (`f1`, `17` tok).

## Stage 1B — 16K Needle-in-a-Haystack & Realistic Continuations
- **16K Needle (`0.15 / 0.50 / 0.85`, all `restored=0`):** **`3/3 → 3/3 PASS`** (`4305 / 4305 / 4304 ms` → `4082 / 4070 / 4092 ms`; `0.15` & `0.85` bit-exact SHAs `12f608821815` / `4b4cc477d7fd`, `0.50` exact key `AX-7137-KQ`).
- **Continuations (`code=256`, `math=256`, `prose=67` EOS):** **`3/3` bit-exact** (`c5179003f5ef`, `cd929b01c9e9`, `090941a156f9`), `0` degenerate loops.
- **DSpark Acceptance Parity (`0` non-finite rejects across all 4 arms):**
  - Pure `P2K/4K/8K` (`a2` vs `b2`): `69.7%` (`76/109`) → **`70.0%`** (`49/70`, **`+0.43%` rel**, within `±2%`).
  - Pure `16K Needle + continuations` (`a1−a2` vs `b1−b2`): `45.64%` (`471/1032`) → **`44.97%`** (`469/1043`, **`-1.47%` rel**, within `±2%`).
  - Combined raw `a1` vs `b1`: `47.9%` (`547/1141`, `3.48 tok/step`) → `46.5%` (`518/1113`, `3.43 tok/step`, `-2.92%` rel — Simpson's paradox from 39 fewer `~70%`-acceptance synthetic `P2048`/`P8192` tokens before earlier EOS).

## Stage 2 — Wire Byte-Ratio Proof (`B70_DSV41_EP_PROFILE=1`, `banners_ok=4/4`)
- **`M=512 / G=0` prefill-only (`102400` routed hits, `40` exchange calls):**
  - `flag=0`: **`1025.0 MiB`** (`10496.00 B/hit`)
  - `flag=1`: **`552.7 MiB`** (`5659.65 B/hit`)
  - **Ratio:** **`1.8545×`** (**`-46.08%` wire bytes**)
- **Exact 40-layer GGUF attribution:** `blk.1..blk.39` (`39/40`) have DPAS-supported `ffn_down_exps` and switch `FP16 (10,240 B/hit)` → `MXFP8 (5,280 B/hit)` (**`1.9394×`**); `blk.0` (`1/40`) has `ffn_down_exps=Q2_K` (`!is_dsv41_dpas_type`) and stays `FP32 (20,480 B/hit)` on both flags:
  - `flag=0`: `(39×10240 + 1×20480) / 40 = 10,496.00 B/hit` (`1,025.0 MiB` exact)
  - `flag=1`: `(39×5280 + 1×20480) / 40 = 5,660.00 B/hit` (`552.73 MiB` exact; measured `5,659.65 B/hit`, `−0.006%`)
- **`M=64 / G=16` short/verify (`M < 128`):** `flag=0` **`10708.73 B/hit`** vs `flag=1` **`10708.73 B/hit`** (**`0.00%` delta** — confirms short & DSpark verify passes stay FP16).
- **Per-pass counter note:** `ep_mxfp8_stats` per-pass/per-layer fallback counters are **not** emitted by binary `d73b71dcce9e` (no rebuild was requested); proof is direct wire-level `B70_DSV41_EP_PROFILE=1` `B/hit` plus the 40-layer GGUF tensor-type audit.

## Stage 3 — Host-Cache Separation (`B70_HOST_CACHE=1 B70_HOST_CACHE_MB=512`, `banners_ok=2/2`)
| Step | `flag=1` `fed_ms` | `restored / eval` | `flag=1` SHA | `flag=0` `fed_ms` | `restored / eval` | `flag=0` SHA |
| --- | ---: | :---: | --- | ---: | :---: | --- |
| `speed_cold` | `1067.69` | `0 / 1024` | `236a9959974e` | `1048.93` | `0 / 1024` | `3f40391c807c` |
| `speed_repeat` | `4.06` | `1024 / 0` | `236a9959974e` | `4.08` | `1024 / 0` | `3f40391c807c` |
| `balanced` | `432.56` | `0 / 1024` | `3f40391c807c` | `462.09` | `0 / 1024` | `236a9959974e` |
| `lossless` | `2433.98` | `0 / 1024` | `d1775bcf1665` | `2460.20` | `0 / 1024` | `d1775bcf1665` |
| `speed_return` | `0.66` | `1024 / 0` | `236a9959974e` | `0.67` | `1024 / 0` | `3f40391c807c` |

- **Separation gate:** `ok=True`, `lossless_sha_matches_flag0=True` (`d1775bcf1665` exact on both arms).

## Next
- Pivot `6× B70 EP6` straight into `#668` (FP4 KV usable long-context capacity & completed-task quality) on the same binary `d73b71dcce9e`.
