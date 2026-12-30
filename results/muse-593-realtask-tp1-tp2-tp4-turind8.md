# Issue #593 & Pre-#580 Baseline — Live Muse 1.5 Real-Task TP1/TP2/TP4 & 32K/64K Deep-Context (TurinD8)

- **Verdict:** **`PASS`** (closes `#593` real-task gap + establishes pre-`#580` `32K`/`64K` deep-context decode baseline)
- **Lane:** `b70-593-muse-realtask-tp-turind8`
- **Host / Cards:** `steve-TURIND8-2L2T`, Intel Arc Pro B70 32 GiB (`TP1=0000:a3:00.0`, `TP2=0000:03:00.0,0000:23:00.0`, `TP4=0000:03:00.0,0000:23:00.0,0000:43:00.0,0000:83:00.0`)
- **Pinned Assets:** `b70_engine` SHA-256 `b56a8655fb9af6987d6558134357b3aab396cba8ce6c895b2a5f72d5e5657143`; `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` SHA-256 `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` (zero edits, zero compiles)
- **Protocol:** `--kv f16 --slots 1`, unprofiled (`B70_PROF=0`, `B70_HOST_CACHE_MB=0`), `G 128`, NEO `26.44`, real non-repetitive dossiers formatted with Muse ATEM template (`effort=low`).
- **Results JSON:** `results/muse-593-realtask-tp1-tp2-tp4-turind8.json` (contains full raw generated token-ID arrays + SHAs for all 32 cells, prompt SHAs, and full break-even/parity details).

## 1. Core Matrix — Real-Task `TP1` / `TP2` / `TP4` (`ctx=16896`, `P2K..P16K`, `G128`)

| TP | Mode | Prompt (`actual`) | Task | Prefill ms (t/s) | Decode ms (t/s, n) | E2E PF+D ms | VRAM Total / Rank (GiB) | Token SHA |
|---|---|---|---|---|---|---:|---|---|
| `TP1` | `balanced` | `P2048` (`2047`) | PASS | 1096.6 (1867 t/s) | 2877.7 (36.49 t/s, n=105) | 3974.3 | 14.48 / 14.48 | `9076335a23e7` |
| `TP1` | `balanced` | `P4096` (`4095`) | TRUNC/MISS | 2173.3 (1884 t/s) | 3489.5 (36.68 t/s, n=128) | 5662.8 | 14.48 / 14.48 | `958beb94fcd7` |
| `TP1` | `balanced` | `P8192` (`8191`) | TRUNC/MISS | 4480.4 (1828 t/s) | 3508.1 (36.49 t/s, n=128) | 7988.6 | 14.48 / 14.48 | `13487561c920` |
| `TP1` | `balanced` | `P16384` (`16381`) | PASS | 9323.9 (1757 t/s) | 2126.7 (35.74 t/s, n=76) | 11450.5 | 14.48 / 14.48 | `eabd0f1bf24e` |
| `TP1` | `lossless` | `P2048` (`2047`) | PASS | 2662.1 (769 t/s) | 3009.9 (34.88 t/s, n=105) | 5672.1 | 14.48 / 14.48 | `9076335a23e7` |
| `TP1` | `lossless` | `P4096` (`4095`) | TRUNC/MISS | 5334.9 (768 t/s) | 3671.6 (34.86 t/s, n=128) | 9006.5 | 14.48 / 14.48 | `958beb94fcd7` |
| `TP1` | `lossless` | `P8192` (`8191`) | TRUNC/MISS | 10860.6 (754 t/s) | 3764.2 (34.00 t/s, n=128) | 14624.9 | 14.48 / 14.48 | `13487561c920` |
| `TP1` | `lossless` | `P16384` (`16381`) | PASS | 22313.6 (734 t/s) | 2366.8 (32.11 t/s, n=76) | 24680.4 | 14.48 / 14.48 | `eabd0f1bf24e` |
| `TP2` | `balanced` | `P2048` (`2047`) | PASS | 810.1 (2527 t/s) | 1760.0 (59.66 t/s, n=105) | 2570.1 | 19.87 / 9.94 | `9076335a23e7` |
| `TP2` | `balanced` | `P4096` (`4095`) | TRUNC/MISS | 1505.8 (2720 t/s) | 2145.5 (59.66 t/s, n=128) | 3651.2 | 19.87 / 9.94 | `958beb94fcd7` |
| `TP2` | `balanced` | `P8192` (`8191`) | TRUNC/MISS | 3115.2 (2629 t/s) | 2217.1 (57.73 t/s, n=128) | 5332.3 | 19.87 / 9.94 | `13487561c920` |
| `TP2` | `balanced` | `P16384` (`16381`) | PASS | 6518.7 (2513 t/s) | 1419.6 (53.54 t/s, n=76) | 7938.2 | 19.87 / 9.94 | `eabd0f1bf24e` |
| `TP2` | `lossless` | `P2048` (`2047`) | PASS | 1807.4 (1133 t/s) | 1826.4 (57.49 t/s, n=105) | 3633.8 | 19.87 / 9.94 | `9076335a23e7` |
| `TP2` | `lossless` | `P4096` (`4095`) | TRUNC/MISS | 3521.5 (1163 t/s) | 2234.8 (57.28 t/s, n=128) | 5756.3 | 19.87 / 9.94 | `958beb94fcd7` |
| `TP2` | `lossless` | `P8192` (`8191`) | TRUNC/MISS | 7140.3 (1147 t/s) | 2309.3 (55.43 t/s, n=128) | 9449.6 | 19.87 / 9.94 | `13487561c920` |
| `TP2` | `lossless` | `P16384` (`16381`) | PASS | 14528.9 (1127 t/s) | 1472.2 (51.63 t/s, n=76) | 16001.0 | 19.87 / 9.94 | `eabd0f1bf24e` |
| `TP4` | `balanced` | `P2048` (`2047`) | PASS | 1078.6 (1898 t/s) | 1209.3 (86.82 t/s, n=105) | 2287.9 | 22.22 / 5.55 | `9076335a23e7` |
| `TP4` | `balanced` | `P4096` (`4095`) | TRUNC/MISS | 2051.4 (1996 t/s) | 1488.2 (86.01 t/s, n=128) | 3539.6 | 22.22 / 5.55 | `958beb94fcd7` |
| `TP4` | `balanced` | `P8192` (`8191`) | TRUNC/MISS | 4186.9 (1956 t/s) | 1565.6 (81.76 t/s, n=128) | 5752.6 | 22.22 / 5.55 | `13487561c920` |
| `TP4` | `balanced` | `P16384` (`16381`) | PASS | 8641.3 (1896 t/s) | 1037.2 (73.28 t/s, n=76) | 9678.4 | 22.22 / 5.55 | `eabd0f1bf24e` |
| `TP4` | `lossless` | `P2048` (`2047`) | PASS | 1819.8 (1125 t/s) | 1324.5 (79.28 t/s, n=105) | 3144.2 | 22.22 / 5.55 | `9076335a23e7` |
| `TP4` | `lossless` | `P4096` (`4095`) | TRUNC/MISS | 3533.6 (1159 t/s) | 1626.6 (78.69 t/s, n=128) | 5160.2 | 22.22 / 5.55 | `958beb94fcd7` |
| `TP4` | `lossless` | `P8192` (`8191`) | TRUNC/MISS | 7153.1 (1145 t/s) | 1713.7 (74.69 t/s, n=128) | 8866.8 | 22.22 / 5.55 | `13487561c920` |
| `TP4` | `lossless` | `P16384` (`16381`) | PASS | 14518.2 (1128 t/s) | 1124.1 (67.61 t/s, n=76) | 15642.3 | 22.22 / 5.55 | `eabd0f1bf24e` |

*(Task note: `P2048` and `P16384` scored `6/6 PASS` across all TP/mode arms; `P4096` and `P8192` hit the `G128` cap identically across all 6 arms — proving **6-way 100% bit-exact parity** on every core prompt length.)*

## 2. TP4 vs TP2 Break-Even Generation Tokens

*(Formula: when TP4 is slower on prefill (`pf_gain_ms < 0`) and faster on decode (`decode_penalty_ms_per_tok < 0`), TP4 overtakes TP2 on E2E wall time at `(-pf_gain_ms) / (-decode_penalty_ms_per_tok)` generated tokens.)*

| Mode / Prompt | Regime | `PF_TP2 - PF_TP4` | TP2 ms/tok | TP4 ms/tok | `d_TP4 - d_TP2` | TP4 Overtakes TP2 |
|---|---|---:|---:|---:|---:|---:|
| `balanced_P2048` | `TP4_slower_pf_faster_dec` | -268.4 ms | 16.762 | 11.517 | -5.244 ms/tok | **51.2 toks** |
| `balanced_P4096` | `TP4_slower_pf_faster_dec` | -545.7 ms | 16.762 | 11.627 | -5.135 ms/tok | **106.3 toks** |
| `balanced_P8192` | `TP4_slower_pf_faster_dec` | -1071.7 ms | 17.321 | 12.232 | -5.090 ms/tok | **210.5 toks** |
| `balanced_P16384` | `TP4_slower_pf_faster_dec` | -2122.6 ms | 18.679 | 13.647 | -5.032 ms/tok | **421.8 toks** |
| `lossless_P2048` | `TP4_slower_pf_faster_dec` | -12.3 ms | 17.394 | 12.614 | -4.780 ms/tok | **2.6 toks** |
| `lossless_P4096` | `TP4_slower_pf_faster_dec` | -12.1 ms | 17.459 | 12.708 | -4.751 ms/tok | **2.5 toks** |
| `lossless_P8192` | `TP4_slower_pf_faster_dec` | -12.7 ms | 18.042 | 13.388 | -4.653 ms/tok | **2.7 toks** |
| `lossless_P16384` | `TP4_dominates_both` | +10.7 ms | 19.370 | 14.791 | -4.579 ms/tok | 0 (TP4 dominates both) |

## 3. Pre-`#580` Deep-Context Baseline (`ctx=66048`, `32K` & `64K`, `TP1` & `TP2`)

Both `32K` and `64K` fit cleanly on **both `TP1` (`15.09 GiB`) and `TP2` (`20.48 GiB` total / `10.24 GiB` per rank)** with `0` faults:

| TP | Mode | Prompt (`actual`) | Task | Prefill ms (t/s) | Decode ms (t/s, n) | E2E PF+D ms | VRAM Total / Rank (GiB) | Token SHA |
|---|---|---|---|---|---|---:|---|---|
| `TP1` | `balanced` | `P32768` (`32759`) | TRUNC/MISS | 20050.6 (1634 t/s) | 3622.2 (35.34 t/s, n=128) | 23672.8 | 15.09 / 15.09 | `0cdeea7e6183` |
| `TP1` | `balanced` | `P65536` (`65529`) | PASS | 45276.1 (1447 t/s) | 2878.2 (33.70 t/s, n=97) | 48154.3 | 15.09 / 15.09 | `1e664d27c7bc` |
| `TP1` | `lossless` | `P32768` (`32759`) | TRUNC/MISS | 46454.1 (705 t/s) | 4300.8 (29.76 t/s, n=128) | 50754.9 | 15.09 / 15.09 | `0cdeea7e6183` |
| `TP1` | `lossless` | `P65536` (`65529`) | TRUNC/MISS | 99471.9 (659 t/s) | 4981.0 (25.70 t/s, n=128) | 104452.9 | 15.09 / 15.09 | `a18154da4229` |
| `TP2` | `balanced` | `P32768` (`32759`) | TRUNC/MISS | 14191.2 (2308 t/s) | 2684.8 (47.67 t/s, n=128) | 16876.0 | 20.48 / 10.24 | `0cdeea7e6183` |
| `TP2` | `balanced` | `P65536` (`65529`) | TRUNC/MISS | 32188.4 (2036 t/s) | 3266.2 (39.19 t/s, n=128) | 35454.7 | 20.48 / 10.24 | `a18154da4229` |
| `TP2` | `lossless` | `P32768` (`32759`) | TRUNC/MISS | 30150.7 (1087 t/s) | 2769.0 (46.23 t/s, n=128) | 32919.7 | 20.48 / 10.24 | `0cdeea7e6183` |
| `TP2` | `lossless` | `P65536` (`65529`) | TRUNC/MISS | 63875.0 (1026 t/s) | 3350.4 (38.20 t/s, n=128) | 67225.4 | 20.48 / 10.24 | `a18154da4229` |

## 4. Pairwise Token-ID Parity & First Divergence

| Prompt | Exact / Total Pairs | First Divergence Details |
|---|---|---|
| `P2048` | 7/7 | ALL EXACT |
| `P4096` | 7/7 | ALL EXACT |
| `P8192` | 7/7 | ALL EXACT |
| `P16384` | 7/7 | ALL EXACT |
| `P32768` | 4/4 | ALL EXACT |
| `P65536` | 2/4 | `balanced_TP1_vs_TP2` idx=3 (8648 vs 18645), `TP1_bal_vs_loss` idx=3 (8648 vs 18645) |

*(All `P2048..P32768` pairs matched **bit-for-bit exact (`32/32`)**! On `P65536`, `TP1 Lossless == TP2 Balanced == TP2 Lossless` (`sha=a18154da4229`, `n=128`), while `TP1 Balanced` diverged at `idx=3` and completed with `PASS` in `97` tokens (`sha=1e664d27c7bc`).)*

## 5. Hygiene

- **Kernel fault check (`journalctl -k --after-cursor`, broad regex):** pre=`14`, post=`14`, **`PRE/POST DIFF=0`**.
- **`dmesg_fault_delta`:** `null` (`dmesg` restricted: Operation not permitted).
- **Stderr faults:** `0/10` processes; **orphans:** `0/10`; **local repo untouched:** `True`; **strict JSON (`allow_nan=False`):** `True`; **forbidden host path leaks:** `0`.
