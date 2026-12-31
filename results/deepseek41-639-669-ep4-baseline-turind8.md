# DeepSeek-V4.1 `#639` / `#669` Live `4× B70 EP4` Offloaded Baseline & Unused-KV Census (`TurinD8`)

- **Wave:** `b70-639-669-ep4-baseline-turind8`
- **Host:** `steve-TURIND8-2L2T` (`4× B70 EP4` via `--pci-cards 0000:03:00.0,0000:23:00.0,0000:43:00.0,0000:83:00.0`, paired against `6× B70 EP6`)
- **Binary / Model:** `arcane/build/b70_engine` (`19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b`, source `dfe0b2a829`), `DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS` + `MXFP8` Engram (`B70_PROF=0`, `B70_HOST_CACHE=0`)
- **Verdict:** **`PASS` — Live `4× B70 EP4` offloaded baseline hits `30.8–35.4 tok/s` decode / `728–1,569 tok/s` prefill (Balanced) and `22.0–25.3 tok/s` / `234–328 tok/s` (Lossless), `0` faults, `0` orphans; `DSpark --spec 5` admits cleanly (`0.715` resident share); `#669` unused FP16 KV reaches `246.1 MiB` (`24` experts) at `ctx=64K` and `4,446.1 MiB` (`455` experts) at `ctx=1M`!**

## 1. `4× B70 EP4` Matrix (`--spec 0`) & `--spec 5` Admission

| Arm | `ctx` | `kv` | Mode | Tier-0 `r0/r1/r2/r3` (of `3840`) | Streamed `r0/r1/r2/r3` | `p2048_math` PF / dec (t/s, len, SHA-12) | `p8192_extract` PF / dec (t/s, len, SHA-12) |
|---|---|---|---|---|---|---|---|
| `ep4_bal_f16_c8k` | `8192` | `f16` | `balanced` | `2880/2881/2924/2966` | `948/947/904/863` | 728.1 / **30.82** (`36t`, `76e67c48c281`) | 1210.6 / **34.40** (`54t`, `cd4f1d8c354d`) |
| `ep4_bal_fp4_c8k` | `8192` | `fp4` | `balanced` | `2887/2883/2931/2972` | `941/944/897/856` | 811.7 / **30.64** (`30t`, `be46b4268874`) | 1421.9 / **34.51** (`54t`, `cd4f1d8c354d`) |
| `ep4_bal_f16_c64k` | `65536` | `f16` | `balanced` | `2884/2875/2922/2963` | `933/945/897/857` | 891.2 / **31.96** (`36t`, `76e67c48c281`) | 1568.7 / **34.77** (`54t`, `cd4f1d8c354d`) |
| `ep4_bal_fp4_c64k` | `65536` | `fp4` | `balanced` | `2887/2879/2925/2969` | `926/934/889/847` | 892.6 / **32.50** (`30t`, `be46b4268874`) | 1544.1 / **35.37** (`54t`, `cd4f1d8c354d`) |
| `ep4_loss_f16_c8k` | `8192` | `f16` | `lossless` | `2885/2878/2924/2969` | `921/929/885/842` | 234.4 / **21.98** (`36t`, `76e67c48c281`) | 327.9 / **25.27** (`54t`, `cd4f1d8c354d`) |

- **`--spec 5` DSpark probe on `4× B70 EP4` (`ctx=8192, kv=f16, balanced`):** **`ADMITTED`** (`rc=0`, `VRAM=123.12 GiB`, **`0.715` VRAM-resident routed-expert share**, Tier-0 `2661/2668/2764/2761`, Tier-2 streamed `1126/1120/1103/1106`, Tier-1 host RAM `498.4 MiB`).
- **EP4 internal parity:** `Balanced f16 == Lossless f16` **`100%` BIT-EXACT** on both `p2048_math` (`76e67c48c281`, `36/36`) and `p8192_extract` (`cd4f1d8c354d`, `54/54`); `Balanced f16 == Balanced fp4` **`100%` BIT-EXACT** on `p8192_extract` (`cd4f1d8c354d`, `54/54`). All `p2048_math` PASS (`TOTAL=1130`, `0` decoy) and all `p8192_extract` score `10/10` (`0` decoy).

## 2. `#669` Unused Compressed-KV Census & Lendable Expert Budget (`4× B70 EP4`)

Live placement: `blocks=0-7|8-19|20-31|32-39, kv20=2, mirrors=3`, `kv_source_layers={2,8,14,20}` (`ratios={2,2,2,1}`). Per-rank rates: **`f16` = `640 / 1280 / 1280 / 1280` (`4,480 B/tok` total)**; **`fp4` = `178 / 356 / 356 / 356` (`1,246 B/tok` total)**. Measured avg routed expert size: **`9.713 MiB/expert`**.

### Corroboration: Live Measured `c8k → c64k` Expert Budget Drop vs Theoretical KV Delta (`57,344` toks)

| Rank | `f16` Measured Drop (MiB) | `f16` Theoretical (MiB) | `fp4` Measured Drop (MiB) | `fp4` Theoretical (MiB) |
|---|---|---|---|---|
| `r0` | 35.10 | 35.00 | 9.60 | 9.73 |
| `r1` | 70.10 | 70.00 | 19.50 | 19.47 |
| `r2` | 70.00 | 70.00 | 19.50 | 19.47 |
| `r3` | 70.00 | 70.00 | 19.50 | 19.47 |

### Measured & Projected Lendable Unused KV Budget

| `kv` | `ctx` | Prompt Toks | Unused Toks | Total Alloc (MiB) | Total Unused (MiB) | Unused `r0/r1/r2/r3` (MiB) | Est. Lendable Experts (Total) |
|---|---|---|---|---|---|---|---|
| `f16` | `8192` | `2048` | `6144` | 35.0 | **26.2** | `3.8/7.5/7.5/7.5` | **`0`** |
| `f16` | `8192` | `7950` | `242` | 35.0 | **1.1** | `0.1/0.3/0.3/0.3` | **`0`** |
| `f16` | `65536` | `2048` | `63488` | 280.0 | **271.2** | `38.8/77.5/77.5/77.5` | **`24`** |
| `f16` | `65536` | `7950` | `57586` | 280.0 | **246.1** | `35.1/70.3/70.3/70.3` | **`24`** |
| `fp4` | `65536` | `2048` | `63488` | 77.9 | **75.4** | `10.8/21.6/21.6/21.6` | **`7`** |
| `fp4` | `65536` | `7950` | `57586` | 77.9 | **68.4** | `9.8/19.6/19.6/19.6` | **`7`** |
| `f16` | `262144` *(proj)* | `7950` | `254194` | 1120.0 | **1086.0** | `155.2/310.3/310.3/310.3` | **`108`** |
| `f16` | `524288` *(proj)* | `7950` | `516338` | 2240.0 | **2206.1** | `315.1/630.3/630.3/630.3` | **`224`** |
| `f16` | `1048576` *(proj)* | `7950` | `1040626` | 4480.0 | **4446.1** | `635.1/1270.3/1270.3/1270.3` | **`455`** |
| `fp4` | `1048576` *(proj)* | `7950` | `1040626` | 1246.0 | **1236.5** | `176.7/353.3/353.3/353.3` | **`126`** |

## 3. Matched `4× B70 EP4` vs `6× B70 EP6` Parity & Speedup (`ctx=8192, --spec 0`)

| Config | Prompt | `EP4` PF / dec (t/s) | `EP6` PF / dec (t/s) | `EP6 / EP4` PF / dec | Bit-Exact (`first_diff`) | `EP4` SHA-12 | `EP6` SHA-12 |
|---|---|---|---|---|---|---|---|
| `bal_f16_c8k` | `p2048_math` | 728.1 / 30.82 | 1438.9 / 34.66 | **1.98× / 1.12×** | `True` (`None`) | `76e67c48c281` | `76e67c48c281` |
| `bal_f16_c8k` | `p8192_extract` | 1210.6 / 34.40 | 3413.2 / 37.57 | **2.82× / 1.09×** | `True` (`None`) | `cd4f1d8c354d` | `cd4f1d8c354d` |
| `bal_fp4_c8k` | `p2048_math` | 811.7 / 30.64 | 1475.8 / 34.65 | **1.82× / 1.13×** | `True` (`None`) | `be46b4268874` | `be46b4268874` |
| `bal_fp4_c8k` | `p8192_extract` | 1421.9 / 34.51 | 3328.8 / 37.50 | **2.34× / 1.09×** | `False` (`4`) | `cd4f1d8c354d` | `1dce918e80c9` |
| `loss_f16_c8k` | `p2048_math` | 234.4 / 21.98 | 414.3 / 23.42 | **1.77× / 1.07×** | `True` (`None`) | `76e67c48c281` | `76e67c48c281` |
| `loss_f16_c8k` | `p8192_extract` | 327.9 / 25.27 | 634.1 / 27.16 | **1.93× / 1.07×** | `True` (`None`) | `cd4f1d8c354d` | `cd4f1d8c354d` |

## Hygiene & Verification

- **`journalctl -k --after-cursor`:** `PRE/POST DIFF=0` (baseline fault count `14`, cursor `s=6bd30a0fa64c403f890aac797e458158;i=7bd14d;b=b687bd06aa244071a66781c6ee32399a;m=16445069b4;t=663de5b91d68d;x=4c9f37bbb965b37e`)
- **`dmesg_fault_delta`:** `null` (restricted: `Operation not permitted`)
- **Orphan processes:** `0`; **Local lab repo:** clean & untouched (`0` modified files); `0` engine/server edits; `0` C++ compiles
- **JSON validation:** strict RFC 8259 (`allow_nan=False`); full raw generated token ID arrays + SHA-256 saved in JSON; zero absolute user/mount path substrings in `.json` and `.md`
