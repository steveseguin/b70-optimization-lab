# DeepSeek-V4.1 #668 Multi-Slot Aggregate KV Capacity Crossover (`--kv f16` vs `--kv fp4`, 6× B70 EP6)

- **Wave:** `b70-668-multislot-cap-turind8`
- **Host:** `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70 32 GiB BMG-G31`, AMD EPYC 9015 8-core, `15 GiB` RAM, `36 GiB` swap)
- **Binary:** `arcane/build/b70_engine` (SHA-256 `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b`, source HEAD `dfe0b2a829`, base results `e0dce451`)
- **Model / Flags:** DeepSeek-V4.1-Flash-1214 `UD-IQ2_XXS`, `--cards 0,1,2,3,4,5 --mode balanced`, `B70_PROF=0`, `B70_HOST_CACHE=0`, zero engine/server edits
- **PCI BDFs:** `r0=0000:03:00.0`, `r1=0000:23:00.0`, `r2=0000:43:00.0`, `r3=0000:83:00.0`, `r4=0000:a3:00.0`, `r5=0000:e3:00.0`
- **Verdict:** **`PASS` — `fp4` delivers `3.0×` zero-offload aggregate KV capacity (`12.0M` vs `4.0M`) and `3.2×` hard-admission aggregate KV capacity (`64.0M` vs `20.0M`) over `f16`, verified live with `16/16 HTTP 200 PASS` at `64×128K` (`8.0M` agg, `100%` GPU-resident).**

## Headline Crossover Thresholds (`--spec 0`, Balanced Mode)

| Threshold | `--kv f16` | `--kv fp4` | `fp4` Advantage |
|---|---|---|---|
| **100% GPU-resident (zero-offload, `offload=0`) ceiling** | **`4.0M` agg** (`32×128K` `r5_free=0.523 GiB`; `64×64K` `r5_free=0.561 GiB`) → offloads at **`4.5M`** (`36×128K`, `72×64K`) | **`12.0M` agg** (`64×192K` `r5_free=0.790 GiB`, `offload=0`; `128×96K` `r5_free=0.687 GiB`) → offloads at **`16.0M`** (`64×256K`, `128×128K`) | **`3.0×` zero-offload KV capacity** |
| **Hard admission refusal (`rc=1`) ceiling** | **`20.0M` agg** (`128×160K`, `351/2560` Tier-0 on `r5`) → **REFUSED at `24.0M`** (`128×192K`, `r3 needs 33967 MiB > 32609 MiB`) | **`64.0M` agg** (`128×512K`, `596/2560` Tier-0 on `r5`) → **REFUSED at `96.0M`** (`128×768K`, `r3 needs 37423 MiB > 32609 MiB`) | **`3.2×` hard-admission KV capacity** |
| **DSpark `--spec 5` multi-slot** | Refused (`--slots > 1`) | Refused (`--slots 4 --ctx 65536 --draft --spec 5` → `rc=2` in `0.13s`: `ERROR: deepseek41 --draft requires --slots 1`) | Single-slot (`--slots 1`) only |

> **Mirror-rank bottleneck:** Ranks `3`, `4`, and `5` hold the heavy source-20 / mirror KV allocations. Under `offload=0`, `r5` hits minimum free VRAM first; once `offload=1` engages, `plan_dsv41_offload` pins `r3/r4/r5` free headroom at `~0.958 / 0.920 / 0.914 GiB` while evicting routed experts to Tier-1 host RAM and Tier-2 NVMe streaming. Hard preflight refusal trips on `r3` when non-expert weights + KV + staging bank + 1 expert exceed `32,609 MiB`.

## Phase 1: Multi-Slot Ready-Only Capacity Sweep (`--spec 0`)

| Config (`slots×ctx`) | Agg KV | `kv` | Admitted | `offload` | `r5` Tier-0 Experts | Loaded (GiB) | `r0/r1/r2/r3/r4/r5` Free (GiB) | `fdinfo` Ready `r5` (GiB) | Notes |
|---|---|---|---|---|---|---|---|---|---|
| `16×128K` | 2.0M | `f16` | YES | — | — | 170.00 | `3.76/4.35/4.17/2.76/2.97/2.54` | 29.311 | pre-offload-parser batch; pinned=`1` / unpinned=`0` |
| `32×64K` | 2.0M | `f16` | YES | — | — | 170.10 | `3.74/4.34/4.16/2.74/2.96/2.51` | 29.336 | pre-offload-parser batch; pinned=`1` / unpinned=`0` |
| `16×128K` | 2.0M | `fp4` | YES | — | — | 161.88 | `4.66/5.25/5.07/4.56/4.77/4.34` | 27.506 | pre-offload-parser batch; pinned=`1` / unpinned=`0` |
| `32×64K` | 2.0M | `fp4` | YES | — | — | 161.98 | `4.64/5.24/5.06/4.55/4.76/4.32` | 27.532 | pre-offload-parser batch; pinned=`1` / unpinned=`0` |
| `32×128K` | 4.0M | `f16` | YES | `0` | `2560/2560` (100%) | 178.17 | `3.05/3.59/3.46/0.75/0.97/0.52` | 31.326 |  |
| `64×64K` | 4.0M | `f16` | YES | `0` | `2560/2560` (100%) | 177.83 | `3.11/3.65/3.53/0.81/1.05/0.56` | 31.288 |  |
| `32×128K` | 4.0M | `fp4` | YES | — | — | 165.11 | `4.30/4.89/4.71/3.85/4.07/3.62` | 28.227 | pre-offload-parser batch; pinned=`1` / unpinned=`0` |
| `64×64K` | 4.0M | `fp4` | YES | — | — | 165.30 | `4.26/4.86/4.68/3.82/4.05/3.57` | 28.278 | pre-offload-parser batch; pinned=`1` / unpinned=`0` |
| `36×128K` | 4.5M | `f16` | YES | `1` | `2362/2560` (92.3%) | 179.56 | `2.40/2.99/2.81/0.96/0.92/0.91` | 30.935 |  |
| `72×64K` | 4.5M | `f16` | YES | `1` | `2355/2560` (92.0%) | 179.66 | `2.36/2.96/2.78/0.96/0.92/0.91` | 30.935 |  |
| `40×128K` | 5.0M | `f16` | YES | — | — | 180.51 | `2.09/2.67/2.49/0.96/0.92/0.91` | 30.938 | pre-offload-parser batch; pinned=`1` / unpinned=`0` |
| `80×64K` | 5.0M | `f16` | YES | — | — | 180.62 | `2.04/2.64/2.46/0.96/0.92/0.92` | 30.933 | pre-offload-parser batch; pinned=`1` / unpinned=`0` |
| `48×128K` | 6.0M | `f16` | YES | — | — | 182.40 | `1.45/2.04/1.86/0.96/0.92/0.92` | 30.932 | pre-offload-parser batch; pinned=`1` / unpinned=`0` |
| `64×128K` | 8.0M | `f16` | YES | `1` | `1894/2560` (74.0%) | 184.85 | `0.96/0.97/0.97/0.96/0.92/0.91` | 30.937 |  |
| `128×64K` | 8.0M | `f16` | YES | — | — | 184.84 | `0.96/0.97/0.97/0.96/0.92/0.91` | 30.935 | pre-offload-parser batch; pinned=`1` / unpinned=`0` |
| `64×128K` | 8.0M | `fp4` | YES | — | — | 171.56 | `3.57/4.17/3.99/2.43/2.66/2.18` | 29.669 | pre-offload-parser batch; pinned=`1` / unpinned=`0` |
| `128×64K` | 8.0M | `fp4` | YES | — | — | 171.95 | `3.49/4.11/3.93/2.35/2.62/2.08` | 29.772 | pre-offload-parser batch; pinned=`1` / unpinned=`0` |
| `64×192K` | 12.0M | `fp4` | YES | `0` | `2560/2560` (100%) | 177.82 | `2.87/3.47/3.29/1.03/1.27/0.79` | 31.060 |  |
| `128×96K` | 12.0M | `fp4` | YES | — | — | 178.21 | `2.80/3.42/3.24/0.96/1.23/0.69` | 31.163 | pre-offload-parser batch; pinned=`1` / unpinned=`0` |
| `64×256K` | 16.0M | `f16` | YES | `1` | `844/2560` (33.0%) | 184.86 | `0.96/0.96/0.96/0.96/0.92/0.91` | 30.939 |  |
| `64×256K` | 16.0M | `fp4` | YES | `1` | `2364/2560` (92.3%) | 179.55 | `2.40/3.00/2.82/0.96/0.92/0.91` | 30.936 |  |
| `128×128K` | 16.0M | `fp4` | YES | — | — | 179.72 | `2.33/2.94/2.76/0.96/0.92/0.92` | 30.934 | pre-offload-parser batch; pinned=`1` / unpinned=`0` |
| `128×160K` | 20.0M | `f16` | YES | `1` | `351/2560` (13.7%) | 185.07 | `0.96/0.96/0.96/0.89/0.85/0.85` | 31.003 |  |
| `128×192K` | 24.0M | `f16` | NO (`rc=1`) | — | — | — | `—` | — | `rank 3 has 32609 MiB free, needs 33967 MiB` |
| `128×256K` | 32.0M | `f16` | NO (`rc=1`) | — | — | — | `—` | — | `rank 3 has 32609 MiB free, needs 44207 MiB` |
| `128×256K` | 32.0M | `fp4` | YES | `1` | `1765/2560` (69.0%) | 184.86 | `0.96/0.97/0.96/0.96/0.92/0.91` | 30.940 |  |
| `128×512K` | 64.0M | `fp4` | YES | `1` | `596/2560` (23.3%) | 184.87 | `0.96/0.96/0.96/0.96/0.92/0.91` | 30.938 |  |
| `128×768K` | 96.0M | `fp4` | NO (`rc=1`) | — | — | — | `—` | — | `rank 3 has 32609 MiB free, needs 37423 MiB` |
| `128×1024K` | 128.0M | `fp4` | NO (`rc=1`) | — | — | — | `—` | — | `rank 3 has 32609 MiB free, needs 48815 MiB` |

### Paired Same-Aggregate VRAM Deltas (`fp4` vs `f16`)

- **`16×128K` (`2M` agg):** `f16` `170.00 GiB` (`r5_free=2.539`) vs `fp4` `161.88 GiB` (`r5_free=4.343`) → **`-8.12 GiB` total / `+1.804 GiB` on `r5`**.
- **`32×64K` (`2M` agg):** `f16` `170.10 GiB` (`r5_free=2.513`) vs `fp4` `161.98 GiB` (`r5_free=4.318`) → **`-8.12 GiB` total / `+1.805 GiB` on `r5`**.
- **`32×128K` (`4M` agg):** `f16` `178.17 GiB` (`r5_free=0.523`) vs `fp4` `165.11 GiB` (`r5_free=3.622`) → **`-13.06 GiB` total / `+3.099 GiB` on `r5`**.
- **`64×64K` (`4M` agg):** `f16` `177.83 GiB` (`r5_free=0.561`) vs `fp4` `165.30 GiB` (`r5_free=3.571`) → **`-12.53 GiB` total / `+3.010 GiB` on `r5`**.
- **`64×128K` (`8M` agg):** `f16` forced to **`offload=1`, `path=epn`, `1894/2560` Tier-0 (`634` NVMe-streamed on `r5`)** vs `fp4` **`offload=0`, `path=ep6`, `2560/2560` (100% GPU-resident), `r5_free=2.180 GiB`**.
- **`64×256K` (`16M` agg):** `f16` drops to **`844/2560` Tier-0 (`33.0%`, `1,685` NVMe-streamed on `r5`)** vs `fp4` **`2364/2560` Tier-0 (`92.3%`, `149` streamed)**.
- **`128×256K` (`32M` agg):** `f16` **HARD REFUSED (`rc=1`, `r3 needs 44207 MiB > 32609 MiB`)** vs `fp4` **ADMITTED (`1765/2560` Tier-0, `69.0%` resident on `r5`)**.

## Phase 2: Live Concurrent HTTP Serving Proof (`universal_server.py`, `64×128K`, `8.0M` agg `--kv fp4`)

- **Server:** unmodified `arcane/serve/universal_server.py --kv fp4 --slots 64 --ctx 131072 --mode balanced --cards 0,1,2,3,4,5` (wrapped via wire tap for raw token ID capture)
- **Placement:** `path=ep6`, `offload=0` (`100%` GPU-resident routed experts; `f16` cannot run zero-offload here — `634` streamed experts on `r5`)
- **Result:** **`16/16 HTTP 200`**, **`16/16 PASS`**, burst wall **`3550.71 ms`**, `worker_resets=0`, `@@ERR=0`, `orphans=[]`
- **Wide-batch telemetry (`/health`):** `requests_total=16`, `tokens_generated=282` (matches wire-tap `298` raw emitted minus `16` trailing EOS=`1` tokens!), `wide_steps=59`, `wide_tokens=987`, `wide_prefill_positions=705`, `wide_decode_positions=282`, `max_batch_seen=15`, `max_wide_slot_id_seen=15`
- **Wire-tap peak decode batch:** `max_batch_width=15` (median **`43.21 ms/step`**, **`347.14 tok/s` aggregate decode**); `WC=16`, `WN batches=43`
- **Host RAM:** before `8073.6 MiB`, min during burst `2243.1 MiB`, after `7670.6 MiB`

### Live DRM `fdinfo` Per-Rank VRAM Residency (GiB)

| Rank | Ready (GiB) | Peak During Burst (GiB) | Post-Burst (GiB) | Delta (GiB) |
|---|---|---|---|---|
| `r0` | 28.239 | 28.294 | 28.294 | `+0.055` |
| `r1` | 27.681 | 27.736 | 27.736 | `+0.055` |
| `r2` | 27.862 | 27.917 | 27.917 | `+0.055` |
| `r3` | 29.424 | 29.479 | 29.479 | `+0.055` |
| `r4` | 29.192 | 29.238 | 29.238 | `+0.046` |
| `r5` | 29.669 | 29.716 | 29.716 | `+0.047` |

### Per-Request HTTP Results (`16` Concurrent Requests, Arrival-Order Slot Assignment)

| Req ID | HTTP | Prompt Toks | Comp Toks | Elapsed (ms) | Expected | Content | Finish | Pass |
|---|---|---|---|---|---|---|---|---|
| `r00_math_17x23` | `200` | `44` | `16` | 2678.94 | `391` | `391` | `stop` | `True` |
| `r01_cap_japan` | `200` | `44` | `18` | 2964.03 | `Tokyo` | `Tokyo` | `stop` | `True` |
| `r02_primes_4` | `200` | `43` | `33` | 3520.78 | `2,3,5,7` | `2,3,5,7` | `stop` | `True` |
| `r03_py_len` | `200` | `47` | `20` | 3192.11 | `6` | `6` | `stop` | `True` |
| `r04_math_19x14` | `200` | `44` | `15` | 3065.85 | `266` | `266` | `stop` | `True` |
| `r05_cap_france` | `200` | `44` | `19` | 3220.24 | `Paris` | `Paris` | `stop` | `True` |
| `r06_chem_gold` | `200` | `44` | `17` | 3191.42 | `Au` | `Au` | `stop` | `True` |
| `r07_planet_red` | `200` | `45` | `18` | 2806.07 | `Mars` | `Mars` | `stop` | `True` |
| `r08_math_256_div_8` | `200` | `44` | `15` | 3161.11 | `32` | `32` | `stop` | `True` |
| `r09_cap_italy` | `200` | `44` | `28` | 3545.36 | `Rome` | `Rome` | `stop` | `True` |
| `r10_chem_silver` | `200` | `44` | `18` | 2846.35 | `Ag` | `Ag` | `stop` | `True` |
| `r11_bits_byte` | `200` | `44` | `11` | 2542.10 | `8` | `8` | `stop` | `True` |
| `r12_math_12sq` | `200` | `42` | `14` | 2762.14 | `144` | `144` | `stop` | `True` |
| `r13_cap_canada` | `200` | `44` | `19` | 3031.89 | `Ottawa` | `Ottawa` | `stop` | `True` |
| `r14_chem_iron` | `200` | `44` | `10` | 2719.79 | `Fe` | `Fe` | `stop` | `True` |
| `r15_http_ok` | `200` | `44` | `11` | 2804.99 | `200` | `200` | `stop` | `True` |

### Wire-Tap Raw Emitted Token IDs by Engine Slot (`0..15`)

> Concurrent HTTP arrival order assigns engine slots dynamically (e.g., `slot=9` matches `pt=43, ct=33` → `r02_primes_4`; `slot=10` matches `pt=47, ct=20` → `r03_py_len`; `slot=15` matches `pt=44, ct=28` → `r09_cap_italy`). Multiset of `(prompt_tokens, non_eos_count)` matches the HTTP table 1:1 (`282` non-EOS + `16` EOS=`1` = `298` raw tokens).

| Slot | `n=` (Prompt) | Non-EOS | Raw IDs (incl. EOS=`1`) | `sha256_csv_ascii` (12) |
|---|---|---|---|---|
| `0` | `44` | `16` | `[2581, 1309, 3287, 1353, 9132, 16, 223, 1002, 12, 1349, 438, 223, 23005, 16, 128822, 23005, 1]` | `fdcb88e19cd2` |
| `1` | `45` | `18` | `[2581, 1309, 3287, 1353, 2329, 16, 6247, 38792, 438, 20236, 16, 21017, 1353, 582, 92073, 3305, 128822, 92073, 1]` | `5995304ab1ca` |
| `2` | `44` | `18` | `[2581, 1309, 3287, 1353, 7380, 16, 25686, 7658, 7380, 4396, 16, 21017, 1353, 582, 11124, 3305, 128822, 11124, 1]` | `0fa197da5267` |
| `3` | `44` | `11` | `[2581, 1309, 3287, 1353, 9132, 16, 223, 26, 16, 128822, 26, 1]` | `c956b66d9f7b` |
| `4` | `42` | `14` | `[2581, 1309, 3287, 1353, 9132, 16, 223, 736, 11768, 438, 9775, 16, 128822, 9775, 1]` | `81ef4cf3fe4a` |
| `5` | `44` | `18` | `[2581, 1309, 3287, 1353, 4593, 2329, 16, 18904, 6310, 30228, 16, 21017, 1353, 4593, 2329, 16, 128822, 106239, 1]` | `dcf701998e35` |
| `6` | `44` | `19` | `[2581, 1309, 3287, 1353, 4593, 2329, 16, 18904, 8642, 48294, 16, 21017, 1353, 4593, 2329, 16, 128822, 111067, 10258, 1]` | `ca8ea188a343` |
| `7` | `44` | `10` | `[2581, 1309, 3287, 1353, 7380, 16, 6611, 16, 128822, 11215, 1]` | `7564dc6a1752` |
| `8` | `44` | `11` | `[2581, 1309, 3287, 1353, 9132, 16, 223, 792, 16, 128822, 792, 1]` | `f80848dca9e5` |
| `9` | `43` | `33` | `[2581, 1309, 3287, 4654, 16, 5978, 2689, 39930, 28, 223, 20, 14, 21, 14, 23, 14, 25, 17919, 100396, 1119, 13564, 16, 21017, 27233, 16, 128822, 20, 14, 21, 14, 23, 14, 25, 1]` | `f06107b4690f` |
| `10` | `47` | `20` | `[2581, 1309, 3287, 1353, 9132, 16, 9080, 2292, 103291, 6528, 438, 223, 24, 16, 21017, 1353, 9132, 16, 128822, 24, 1]` | `0b1dccfc93e4` |
| `11` | `44` | `15` | `[2581, 1309, 3287, 1353, 9132, 16, 223, 511, 12, 929, 31, 17831, 16, 128822, 17831, 1]` | `f618f0df7006` |
| `12` | `44` | `19` | `[2581, 1309, 3287, 1353, 4593, 2329, 16, 18904, 8760, 11111, 16, 21017, 27233, 1353, 4593, 2329, 16, 128822, 51119, 1]` | `1765cde8354d` |
| `13` | `44` | `17` | `[2581, 1309, 3287, 1353, 7380, 16, 10243, 7380, 21556, 16, 21017, 1353, 582, 48865, 3305, 128822, 48865, 1]` | `06a122b865b7` |
| `14` | `44` | `15` | `[2581, 1309, 3287, 1353, 9132, 16, 223, 9636, 17, 26, 31, 2111, 16, 128822, 2111, 1]` | `35b79f5155c2` |
| `15` | `44` | `28` | `[2581, 1309, 3287, 1353, 4593, 2329, 16, 18904, 14251, 16235, 16, 21017, 1353, 4593, 2329, 16, 582, 98455, 3305, 35857, 1119, 59266, 33, 6688, 16235, 16, 128822, 98455, 1]` | `403a0f86b807` |

## Hygiene & Verification

- **`journalctl -k --after-cursor`:** `PRE/POST DIFF=0` (baseline fault count `14`, cursor `s=6bd30a0fa64c403f890aac797e458158;i=7bd14d;b=b687bd06aa244071a66781c6ee32399a;m=16445069b4;t=663de5b91d68d;x=4c9f37bbb965b37e`)
- **`dmesg_fault_delta`:** `null` (restricted: `Operation not permitted`)
- **Orphan processes:** `0` (`b70_engine` / `universal_server.py`)
- **Local lab repo:** clean & untouched (`0` modified files); `0` engine/server edits; `0` C++ compiles
- **JSON validation:** strict RFC 8259 (`allow_nan=False`, no `NaN`/`Infinity`); zero absolute user/mount path substrings in `.json` and `.md`
