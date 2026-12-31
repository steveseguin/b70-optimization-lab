# DeepSeek-V4.1 `6× B70 EP6` `--kv fp4` + `--spec 5` DSpark at Occupied `32K`/`64K`/`126K` & `64K` Lossless Parity (`TurinD8`)

- **Wave:** `b70-dsv41-ep6-fp4-dspark-longctx-turind8`
- **Host:** `steve-TURIND8-2L2T` (`6× B70 EP6` `03/23/43/83/a3/e3`)
- **Binary / Model:** `b70_engine` (`19b0c3d90312`), `DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS` + `MXFP8` Engram + `dspark-Q8_0` (`B70_PROF=0`, `B70_HOST_CACHE=0`)
- **Verdict:** **`PASS` — `9/9` admitted evals `PASS`, `4/4` (`100%`) `--spec 5 == --spec 0` BIT-EXACT (`0` empty drafts, `0` nonfinite rejects), and `5/5` (`100%`) `64K` arms BIT-EXACT vs Lossless FP16 (`sha=990a21f1f4ad`)! `fp4 + DSpark --spec 5` delivers `133.33 tok/s` (`3.78×`, `86.4%` accept / `5.45 tok/step`) at `32K`, `74.43 tok/s` (`2.99×`) at `64K` (`70.37 t/s` on `f16` anchor), and `84.45 tok/s` (`3.02×`, `62.5%` accept / `4.33 tok/step`) at `126K`; `lossless --kv fp4` fails closed (`rc=2`). `0` orphans, `DIFF=0`!**

## 1. Part 1 — Occupied `32K` / `64K` / `126K` `--spec 5` DSpark vs `--spec 0` (`Balanced`)

| Config (`pt`) | Prompt | `--spec 0` PF / Dec (t/s) | `--spec 5` PF / Dec (t/s) | Speedup (`s5/s0`) | Accept (`acc/drf`) / `tok/step` (rej) | Bit-Exact (`SHA-12`) |
|---|---|---|---|---|---|---|
| `32K fp4` (`32000`) | `task_32k_code` | 3215.32 / 35.27 | 3411.7 / **133.33** | **`3.78×`** | `86.4%` (`89/103`) / `5.45` (`0`) | **`True`** (`a679ce0e9aa0`) |
| `64K fp4` (`64000`) | `task_64k_ledger` | 3520.3 / 24.89 | 3531.29 / **74.43** | **`2.99×`** | `45.5%` (`5/11`) / `3.5` (`0`) | **`True`** (`990a21f1f4ad`) |
| `64K f16` (`64000`) | `task_64k_ledger` | 3624.7 / 22.7 | 3610.65 / **70.37** | **`3.10×`** | `41.7%` (`5/12`) / `3.5` (`0`) | **`True`** (`990a21f1f4ad`) |
| `126K fp4` (`126000`) | `task_128k_audit` | 3450.86 / 27.95 | 3435.14 / **84.45** | **`3.02×`** | `62.5%` (`10/16`) / `4.33` (`0`) | **`True`** (`55d16a3bf37d`) |

## 2. Part 2 — Occupied `64K` `5`-Way Parity & Speedup vs `Lossless FP16` (`task_64k_ledger`, `64,000t`)

| Arm | Mode / KV / `spec` | PF (t/s) | Dec (t/s) | `PF / Loss` | `Dec / Loss` | Bit-Exact vs `loss_f16` (`SHA-12`) | Eval |
|---|---|---|---|---|---|---|---|
| `ep6_64k_bal_f16_s0` | `balanced` / `f16` / `s0` | **3624.7** | **22.7** | `5.41×` | `1.53×` | **`True`** (`990a21f1f4ad`) | **`PASS`** (`FINAL_SUM=1436`) |
| `ep6_64k_bal_f16_s5` | `balanced` / `f16` / `s5` | **3610.65** | **70.37** | `5.39×` | `4.74×` | **`True`** (`990a21f1f4ad`) | **`PASS`** (`FINAL_SUM=1436`) |
| `ep6_64k_bal_fp4_s0` | `balanced` / `fp4` / `s0` | **3520.3** | **24.89** | `5.25×` | `1.68×` | **`True`** (`990a21f1f4ad`) | **`PASS`** (`FINAL_SUM=1436`) |
| `ep6_64k_bal_fp4_s5` | `balanced` / `fp4` / `s5` | **3531.29** | **74.43** | `5.27×` | `5.01×` | **`True`** (`990a21f1f4ad`) | **`PASS`** (`FINAL_SUM=1436`) |
| `ep6_64k_loss_f16_s0` | `lossless` / `f16` / `s0` | **670.12** | **14.84** | `1.00×` | `1.00×` | **`True`** (`990a21f1f4ad`) | **`PASS`** (`FINAL_SUM=1436`) |

- **Fail-closed `lossless --kv fp4` guard (`ep6_64k_loss_fp4_refusal`):** `admitted=False`, `rc=2`, stderr: `ERROR: deepseek41 --kv fp4 is lossy and cannot run --mode lossless; use --mode balanced or speed`.

## 3. Live `fdinfo` VRAM (`r0..r5`) & Host `MemAvailable`

| Arm | Loaded VRAM (GiB) | `fdinfo` Ready `r0..r5` (GiB) | `MemAvailable` Before → Ready → Min → After (MiB) |
|---|---|---|---|
| `ep6_32k_bal_fp4_s0` | `158.72` | `26.79/26.24/26.42/26.59/26.38/26.80` | `4005 → 1336 → 1046 → 6712` |
| `ep6_32k_bal_fp4_s5` | `166.65` | `28.04/27.50/27.63/27.79/27.59/28.65` | `6712 → 4533 → 2752 → 7840` |
| `ep6_64k_bal_fp4_s0` | `158.77` | `26.79/26.25/26.43/26.60/26.39/26.81` | `7863 → 5288 → 3145 → 8336` |
| `ep6_64k_bal_fp4_s5` | `166.7` | `28.05/27.51/27.64/27.80/27.60/28.66` | `8354 → 5428 → 3088 → 7822` |
| `ep6_64k_bal_f16_s5` | `166.95` | `28.08/27.53/27.66/27.86/27.66/28.72` | `7843 → 4875 → 3006 → 8285` |
| `ep6_126k_bal_fp4_s0` | `158.86` | `26.80/26.26/26.44/26.62/26.42/26.84` | `7854 → 4952 → 2628 → 7719` |
| `ep6_126k_bal_fp4_s5` | `166.79` | `28.06/27.52/27.65/27.82/27.62/28.68` | `7729 → 4787 → 3123 → 8433` |
| `ep6_64k_bal_f16_s0` | `159.02` | `26.82/26.28/26.46/26.65/26.45/26.87` | `8321 → 4889 → 2704 → 7656` |
| `ep6_64k_loss_f16_s0` | `158.79` | `26.77/26.24/26.42/26.60/26.42/26.82` | `7662 → 4002 → 2468 → 7700` |

## Hygiene & Verification

- **`journalctl -k --after-cursor`:** `PRE/POST DIFF=0` (baseline fault count `14`, cursor `s=6bd30a0fa64c403f890aac797e458158;i=7bd14d;b=b687bd06aa244071a66781c6ee32399a;m=16445069b4;t=663de5b91d68d;x=4c9f37bbb965b37e`)
- **`dmesg_fault_delta`:** `null` (restricted: `Operation not permitted`)
- **Orphan processes:** `0`; **Local lab repo:** clean & untouched (`0` modified files); `0` engine/CLI/server edits; `0` C++ compiles
- **JSON validation:** strict RFC 8259 (`allow_nan=False`, constant-rejecting parse); full raw generated token ID arrays + SHA-256 saved in JSON; zero absolute user or mount path substrings in `.json` and `.md`
