# DeepSeek-V4.1 Live `4× B70 EP4` `--spec 5` DSpark & `8`-Slot Multi-Slot HTTP Qualification (`TurinD8`)

- **Wave:** `b70-ep4-dspark-multislot-turind8`
- **Host:** `steve-TURIND8-2L2T` (`4× B70 EP4` via `--pci-cards 0000:03:00.0,0000:23:00.0,0000:43:00.0,0000:83:00.0` / `--cards 0,1,2,3`, matched against `6× B70 EP6`)
- **Binary / Model:** `arcane/build/b70_engine` (`19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b`, source `dfe0b2a829`), `DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS` + `MXFP8` Engram + `dspark-Q8_0` (`B70_PROF=0`)
- **Verdict:** **`PASS` — `EP4 --spec 5` DSpark admits `5/5` arms (`0` rejects, `0` empty drafts, `10/10` bit-exact vs `EP4 --spec 0`!), hitting `57.4–79.1 tok/s` Balanced (`1.85–2.48×` speedup) and `47.1–48.2 tok/s` Lossless (`1.91–2.14×`); unmodified `universal_server.py --slots 8 --ctx 8192` passes `8/8 HTTP 200 / EOS / PASS` on both `f16` (`36.10 t/s` goodput, `maxB=8 @ 75.16 t/s`) and `fp4` (`57.14 t/s` goodput, `maxB=8 @ 155.52 t/s` = `2.07×` `B=8` decode vs `f16`!), `0` faults, `0` orphans, `0 @@ERR`!**

## 1. Live `4× B70 EP4 --spec 5` DSpark Matrix (`ctx=8K` & `64K`, `B70_HOST_CACHE=0`)

| Arm | `ctx` | `kv` | Mode | Res Share | Tier-0 `r0/r1/r2/r3` (Streamed) | `DSpark` Accept / `tok/step` (rej) | `p2048_math` PF / dec (t/s, SHA-12) | `p8192_extract` PF / dec (t/s, SHA-12) |
|---|---|---|---|---|---|---|---|---|
| `ep4_s5_bal_f16_c8k` | `8192` | `f16` | `balanced` | `0.715` | `2663/2669/2763/2765` (`1137/1131/1117/1115`) | `79.3%` (`69/87`) / `4.29` (`0`) | 828.33 / **69.36** (`36t`, `76e67c48c281`) | 1453.08 / **67.36** (`54t`, `cd4f1d8c354d`) |
| `ep4_s5_bal_fp4_c8k` | `8192` | `fp4` | `balanced` | `0.715` | `2665/2671/2763/2764` (`1135/1129/1117/1116`) | `68.9%` (`62/90`) / `3.82` (`0`) | 825.88 / **57.35** (`30t`, `be46b4268874`) | 1492.24 / **75.49** (`54t`, `cd4f1d8c354d`) |
| `ep4_s5_bal_f16_c64k` | `65536` | `f16` | `balanced` | `0.713` | `2656/2657/2754/2754` (`1117/1116/1100/1100`) | `79.3%` (`69/87`) / `4.29` (`0`) | 875.35 / **79.1** (`36t`, `76e67c48c281`) | 1558.1 / **77.51** (`54t`, `cd4f1d8c354d`) |
| `ep4_s5_bal_fp4_c64k` | `65536` | `fp4` | `balanced` | `0.715` | `2662/2669/2762/2761` (`1110/1104/1091/1091`) | `68.9%` (`62/90`) / `3.82` (`0`) | 850.25 / **59.98** (`30t`, `be46b4268874`) | 1514.96 / **78.33** (`54t`, `cd4f1d8c354d`) |
| `ep4_s5_loss_f16_c8k` | `8192` | `f16` | `lossless` | `0.715` | `2663/2670/2762/2762` (`1110/1103/1091/1090`) | `83.1%` (`69/83`) / `4.29` (`0`) | 237.55 / **47.05** (`36t`, `76e67c48c281`) | 332.47 / **48.21** (`54t`, `cd4f1d8c354d`) |

- **Eval & Parity:** `10/10` evals **`PASS`** (`TOTAL=1130`, `10/10` extract checks, `0` decoys, `100%` `eos=True`). Live `fdinfo` VRAM at ready: `30.84–30.90 GiB/rank` across `r0..r3` (`r4, r5` untouched at `0.002 GiB`).
- **Internal `EP4 --spec 5` vs `EP4 --spec 0` Parity:** **`10/10` (`100%`) BIT-EXACT** raw token IDs (`first_diff_idx=None` on every prompt & arm)!

### `EP4 --spec 5` Speedup vs `EP4 --spec 0`

| Config | Prompt | `EP4 --spec 0` dec (t/s) | `EP4 --spec 5` dec (t/s) | Speedup (`s5/s0`) | Bit-Exact (`first_diff`) | SHA-12 |
|---|---|---|---|---|---|---|
| `bal_f16_c8k` | `p2048_math` | 30.82 | **69.36** | **2.25×** | `True` (`None`) | `76e67c48c281` |
| `bal_f16_c8k` | `p8192_extract` | 34.4 | **67.36** | **1.96×** | `True` (`None`) | `cd4f1d8c354d` |
| `bal_fp4_c8k` | `p2048_math` | 30.64 | **57.35** | **1.87×** | `True` (`None`) | `be46b4268874` |
| `bal_fp4_c8k` | `p8192_extract` | 34.51 | **75.49** | **2.19×** | `True` (`None`) | `cd4f1d8c354d` |
| `bal_f16_c64k` | `p2048_math` | 31.96 | **79.1** | **2.48×** | `True` (`None`) | `76e67c48c281` |
| `bal_f16_c64k` | `p8192_extract` | 34.77 | **77.51** | **2.23×** | `True` (`None`) | `cd4f1d8c354d` |
| `bal_fp4_c64k` | `p2048_math` | 32.5 | **59.98** | **1.85×** | `True` (`None`) | `be46b4268874` |
| `bal_fp4_c64k` | `p8192_extract` | 35.37 | **78.33** | **2.21×** | `True` (`None`) | `cd4f1d8c354d` |
| `loss_f16_c8k` | `p2048_math` | 21.98 | **47.05** | **2.14×** | `True` (`None`) | `76e67c48c281` |
| `loss_f16_c8k` | `p8192_extract` | 25.27 | **48.21** | **1.91×** | `True` (`None`) | `cd4f1d8c354d` |

## 2. Matched `4× B70 EP4 --spec 5` vs `6× B70 EP6 --spec 5` (`ctx=8192`)

| Config | Prompt | `EP4 s5` PF / dec (t/s) | `EP6 s5` PF / dec (t/s) | `EP6 / EP4` PF / dec | `EP4` Retention | Bit-Exact (`first_diff`) | `EP4` / `EP6` SHA-12 |
|---|---|---|---|---|---|---|---|
| `bal_f16_c8k` | `p2048_math` | 828.33 / 69.36 | 1528.56 / 129.98 | **1.84× / 1.87×** | `53.4%` | `True` (`None`) | `76e67c48c281` / `76e67c48c281` |
| `bal_f16_c8k` | `p8192_extract` | 1453.08 / 67.36 | 3423.11 / 102.92 | **2.36× / 1.53×** | `65.4%` | `True` (`None`) | `cd4f1d8c354d` / `cd4f1d8c354d` |
| `bal_fp4_c8k` | `p2048_math` | 825.88 / 57.35 | 1500.18 / 125.11 | **1.82× / 2.18×** | `45.8%` | `True` (`None`) | `be46b4268874` / `be46b4268874` |
| `bal_fp4_c8k` | `p8192_extract` | 1492.24 / 75.49 | 3324.04 / 121.97 | **2.23× / 1.62×** | `61.9%` | `False` (`4`) | `cd4f1d8c354d` / `1dce918e80c9` |
| `loss_f16_c8k` | `p2048_math` | 237.55 / 47.05 | 418.15 / 52.92 | **1.76× / 1.12×** | `88.9%` | `True` (`None`) | `76e67c48c281` / `76e67c48c281` |
| `loss_f16_c8k` | `p8192_extract` | 332.47 / 48.21 | 633.8 / 57.26 | **1.91× / 1.19×** | `84.2%` | `True` (`None`) | `cd4f1d8c354d` / `cd4f1d8c354d` |

- **DSpark timing breakdown (`EP4` vs `EP6`, cumulative per 2-prompt run):**
  - `bal_f16_c8k`: `EP4`: `[DeepSeek41] spec dspark(k=5): 21 verify steps, 87 drafted, 69 accepted (79.3%), 4.29 tokens/step, 0 empty drafts (0 reject) | draft 0.138 s, verify 1.181 s, inject 346 rows 0.002 s` | `EP6`: `[DeepSeek41] spec dspark(k=5): 20 verify steps, 106 drafted, 70 accepted (66.0%), 4.50 tokens/step, 0 empty drafts (0 reject) | draft 0.068 s, verify 0.723 s, inject 346 rows 0.002 s`
  - `bal_fp4_c8k`: `EP4`: `[DeepSeek41] spec dspark(k=5): 22 verify steps, 90 drafted, 62 accepted (68.9%), 3.82 tokens/step, 0 empty drafts (0 reject) | draft 0.140 s, verify 1.097 s, inject 340 rows 0.002 s` | `EP6`: `[DeepSeek41] spec dspark(k=5): 20 verify steps, 107 drafted, 78 accepted (72.9%), 4.90 tokens/step, 0 empty drafts (0 reject) | draft 0.069 s, verify 0.718 s, inject 354 rows 0.001 s`
  - `loss_f16_c8k`: `EP4`: `[DeepSeek41] spec dspark(k=5): 21 verify steps, 83 drafted, 69 accepted (83.1%), 4.29 tokens/step, 0 empty drafts (0 reject) | draft 0.147 s, verify 1.738 s, inject 346 rows 0.008 s` | `EP6`: `[DeepSeek41] spec dspark(k=5): 21 verify steps, 85 drafted, 69 accepted (81.2%), 4.29 tokens/step, 0 empty drafts (0 reject) | draft 0.081 s, verify 1.527 s, inject 346 rows 0.007 s`
- **`EP6 --spec 5` vs `EP6 --spec 0` parity:** **`6/6` (`100%`) BIT-EXACT** (`bal_f16_c8k`: `3.75×` on `p2048` & `2.74×` on `p8192`; `bal_fp4_c8k`: `3.61×` / `3.25×`; `loss_f16_c8k`: `2.26×` / `2.11×`). Note `EP4` retains `84.2–88.9%` of `EP6` decode in Lossless `--spec 5`, and `53.4–65.4%` (`f16`) / `45.8–61.9%` (`fp4`) in Balanced `--spec 5` (where `EP6` runs all-resident drafting `0.068s` vs `0.138s` and verify `0.723s` vs `1.181s`).

## 3. Live `4× B70 EP4` `8`-Slot Multi-Slot HTTP Serving (`universal_server.py --slots 8 --ctx 8192`)

Unmodified `universal_server.py --cards 0,1,2,3 --slots 8 --ctx 8192 --mode balanced --kv {f16,fp4} --tool-dialect deepseek_dsml` (`--spec 0`, `B70_PROF=0`, `B70_HOST_CACHE_MB=1024`, transparent stdio wire-tap). Live `fdinfo` confirmed `--cards 0,1,2,3` binds strictly to `r0..r3` (`0000:03:00.0, 0000:23:00.0, 0000:43:00.0, 0000:83:00.0`; `r4, r5` untouched at `0.002 GiB`).

| Arm | `HTTP 200` / Finish / `PASS` | Burst Wall (s) | `pt` / `ct` | Goodput (t/s) | Wire-Tap `WN` agg / `maxB=8` (t/s) | `WR` Restored (`ms` sample) | `tap_err` | `fdinfo` Ready / Peak `r0..r3` (GiB) |
|---|---|---|---|---|---|---|---|---|
| `ep4_http8_bal_f16_c8k` | **8/8 / 8/8 / 8/8** | 23.793 | `9900` / `859` | **36.1** | `51.58` / **`75.16`** (`maxB=8`) | `7050` (`8` cmds, `3.18–3.89 ms`) | **`0`** | `30.85/30.90/30.90/30.94` / `30.91/30.96/30.96/30.99` |
| `ep4_http8_bal_fp4_c8k` | **8/8 / 8/8 / 8/8** | 16.487 | `9900` / `942` | **57.14** | `82.36` / **`155.52`** (`maxB=8`) | `7050` (`8` cmds, `1.13–1.24 ms`) | **`0`** | `30.84/30.89/30.90/30.93` / `30.91/30.96/30.96/30.99` |

- **Headline `fp4` vs `f16` on `4× B70 EP4 --slots 8 --ctx 8192`:** **`fp4` delivers `2.07×` `maxB=8` decode (`155.52` vs `75.16 t/s`), `1.60×` aggregate `WN` decode (`82.36` vs `51.58 t/s`), `1.58×` goodput (`57.14` vs `36.10 t/s`), and `1.44×` shorter burst wall (`16.49s` vs `23.79s`)** while generating more tokens (`942` vs `859`), with `WR` restore dropping **`2.7×`** (`1.13–1.22 ms` vs `3.18–3.22 ms`) despite nearly identical Tier-0 counts (`+11..+13` experts/rank on `fp4`: `2891/2884/2925/2966` vs `2880/2872/2912/2957`).
- **Exact wire-tap multiset verification:** `sorted(completion_tokens + 1_eos) == sorted(len(tap_raw_ids))` verified **`8/8`** on both `f16` and `fp4` (`0 @@ERR`, `0` resets, `8` distinct sequences per arm).
- **Per-request breakdown:** `3` math (`m00, m01, m02`), `2` JSON (`j00, j01`), `3` DSML `tool_calls` (`t00, t01, t05`) — all `8/8` passed exact rubric checks (`stop` or `tool_calls`) on both KV formats.

## Hygiene & Verification

- **`journalctl -k --after-cursor`:** `PRE/POST DIFF=0` (baseline fault count `14`, cursor `s=6bd30a0fa64c403f890aac797e458158;i=7bd14d;b=b687bd06aa244071a66781c6ee32399a;m=16445069b4;t=663de5b91d68d;x=4c9f37bbb965b37e`)
- **`dmesg_fault_delta`:** `null` (restricted: `Operation not permitted`)
- **Orphan processes:** `0`; **Local lab repo:** clean & untouched (`0` modified files); `0` engine/server edits; `0` C++ compiles
- **JSON validation:** strict RFC 8259 (`allow_nan=False`, constant-rejecting parse); full raw generated token ID arrays + SHA-256 saved in JSON; zero absolute user/mount path substrings in `.json` and `.md`
