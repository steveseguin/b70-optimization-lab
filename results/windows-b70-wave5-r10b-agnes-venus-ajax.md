# Round 10B — Wave-5 Win11 9-Tuple Receipts (`ee42a70693` / `arcane.exe A93B15B2`)

**Source report SHA-256:** `8c44d9e8dd4ff6d677d7c263ab9b772c3ddb53e9f695b53d2667674f8e0eb54d` (hostname redacted and local temp log link removed for public archive)  
**Machine:** Dell Pro Max Tower T2 FCT2250 (hostname redacted; Core Ultra 5 235 14C/14T, 15.5 GiB RAM, Intel Arc Pro B70 32 GiB `PCI\VEN_8086&DEV_E223`, driver `32.0.101.8976`, `ze_loader.dll 1.32.0.0`, Windows 11 Home build 26300)  
**Binary:** `arcane.exe` `Arcane v2.12-universal` (`A93B15B24345151A03BC2D1F3C3F9B72BA10E03D6B6225F6A7885B87847B1ED4`, R10 ZIP `d4b39af4…0468f`, commit `ee42a70693`)  
**Environment:** Bare `PATH=C:\Windows\System32;C:\Windows`, `ONEAPI_ROOT`, `SYCL_DEVICE_FILTER`, `ONEAPI_DEVICE_SELECTOR` cleared; zero system Python, zero oneAPI, zero `dotnet`.  
**Protocol:** Greedy **`T=0`**, `--serve` with deterministic **`3,148`-token** stdin (`long3148.stdin.txt`, `16,239` B, `vocab=248320` shared IDs, `R / F <3148> / G 64 / R / Q`) for 8K/32K rows; `--chat` (`--gen 128`) for `mtp=2` vs `mtp=0`; `--wide-bench 2/4` (`--gen 64`, `slot_ctx=2048` clamped, `mtp=0`). Raw log: `r10b-results.json` (`22/22` `rc=0`, retained on test host, not committed in-repo).

> **Methodology caveat:** R8C/R8D's original `long.stdin.txt` files were not retained on disk, so R10B used a fresh deterministic `3,148`-token repeated-ID prompt (`long3148.stdin.txt`). Different prompt tokens can shift `mtp=2` draft acceptance rates slightly in `--serve` rows; `s1 --chat` and `--wide-bench` prompts are **100% identical** to R8C/R8D.

## 1. Exact Model Artifacts (Verified SHA-256 & Sizes)

| Model | File | Bytes | GiB | SHA-256 |
|---|---|---:|---:|---|
| Venus Q4_K_M | `Agent-Venus-35BA3B-Q4_K_M.gguf` | `35,184,587,584` | `32.768` | `874cf2eb5d62506f8e6233d2efe3e75aed4f3a9a8c1f15cffe31d85cdc26191e` |
| Agnes Q4_K_M | `Agnes-3.1-Flash-Q4_K_M.gguf` | `38,742,420,832` | `36.082` | `061654ce221a73874615d5ede66f7c393c60d05d060743d656fd8f16dec060ed` |
| Ajax-9B Q4_K_M | `ajax-base-Q4_K_M.gguf` | `5,780,098,720` | `5.383` | `0484bdb9ce47c5ffc3f2bdee86c1a7a6a91ae3b31a1563baf73d707160b63723` |
| Ajax-9B LoRA | `ajax-adapter-f32.gguf` | `346,260,896` | `0.322` | `9829109f27c7cd01a9ab11e3e9a1a4d8ed1b000d776d373aad05aec43428184f` |

## 2. Full 9-Tuple Receipts (`22/22` `rc=0`, `pfAlloc=2,944→2,944 MiB` post-exit on every run)

### 2.1 `Agent-Venus-35BA3B-Q4_K_M` (`qwen4exp MoE 256x8`, `L=41`)
| Tag | `ctx` / `kv` / `mode` / `mtp` | `prompt_n` | Load (s) | VRAM | PF (tok/s) | DC (tok/s) | vs R8C PF / DC | Commit `pre→peak/lim` (MiB) | `minFR` (MiB) |
|---|---|---:|---:|---:|---:|---:|---|---|---:|
| `v-s1-chat-mtp2` | `4096 / f16 / lossless / 2` | `35` | `24.51` | `23.41 GiB` | `506.5` | **`131.13`** (`1.85 tok/st`, `42.4%`) | `-2.9%` DC (`135.01`) | `6,739→31,837/32,237` | `192.0` |
| `v-s1-chat-mtp0` | `4096 / f16 / lossless / 0` | `35` | `25.45` | `22.52 GiB` | `645.1` | **`113.88`** (`mtp=2`: `+15.1%`) | `-1.6%` DC (`115.77`) | `6,752→30,902/31,222` | `191.6` |
| `v-ll-f16-8k` | `8192 / f16 / lossless / 2` | `3,148` | `26.41` | `23.50 GiB` | `1,926.8` | `152.92` | `+0.9%` / `-7.6%`\* | `6,772→32,164/33,309` | `186.4` |
| `v-bal-f16-8k` | `8192 / f16 / balanced / 2` | `3,148` | `26.74` | `23.50 GiB` | `2,796.8` | `145.62` | `+0.3%` / `+1.2%` | `6,744→32,059/33,338` | `165.5` |
| `v-bal-q8-8k` | `8192 / q8_0 / balanced / 2` | `3,148` | `27.78` | `23.42 GiB` | `2,851.5` | `144.73` | `+0.5%` / `-1.2%` | `6,743→31,914/33,277` | `186.3` |
| `v-ll-f16-32k` | `32768 / f16 / lossless / 2` | `3,148` | `27.22` | `22.94 GiB` | `1,874.1` | `154.92` | `+1.3%` / `+0.6%` | `6,683→31,544/32,259` | `193.2` |
| `v-bal-q8-32k` | `32768 / q8_0 / balanced / 2` | `3,148` | `26.86` | `22.97 GiB` | `2,761.8` | `147.45` | `+0.9%` / `-1.7%` | `6,678→31,456/32,255` | `188.9` |
| `v-wide2` | `2048×2 / f16 / lossless / 0` | `P=4×2` | `25.73` | `22.07 GiB` | `108.5 agg` | **`175.10 agg`** (`130/130 EXACT`) | `+4.1%` / **`-2.9%`** (`180.29`) | `6,707→30,262/31,268` | `192.1` |
| `v-wide4` | `2048×4 / f16 / lossless / 0` | `P=4×4` | `25.96` | `22.28 GiB` | `196.1 agg` | **`261.82 agg`** (`260/260 EXACT`) | `+6.8%` / **`-3.6%`** (`271.49`) | `6,689→30,421/31,197` | `196.8` |

\*Different `3,148t` stdin affects `mtp=2` acceptance rate on Venus `--serve` rows.

### 2.2 `Agnes-3.1-Flash-Q4_K_M` (`qwen4exp MoE 256x8`, `L=49`)
| Tag | `ctx` / `kv` / `mode` / `mtp` | `prompt_n` | Load (s) | VRAM | PF (tok/s) | DC (tok/s) | vs R8D PF / DC | Commit `pre→peak/lim` (MiB) | `minFR` (MiB) |
|---|---|---:|---:|---:|---:|---:|---|---|---:|
| `a-s1-chat-mtp2` | `4096 / f16 / lossless / 2` | `35` | `30.97` | `26.73 GiB` | `514.7` | **`137.12`** (`2.09 tok/st`, `54.4%`) | `-3.6%` DC (`142.22`) | `6,653→35,322/36,424` | `188.6` |
| `a-s1-chat-mtp0` | `4096 / f16 / lossless / 0` | `35` | `29.48` | `25.87 GiB` | `645.8` | **`93.07`** (`mtp=2`: `+47.3%`) | `0.0%` DC (`93.08`) | `6,686→34,327/35,351` | `193.4` |
| `a-ll-f16-8k` | `8192 / f16 / lossless / 2` | `3,148` | `31.12` | `26.84 GiB` | `2,968.8` | `196.69` | `+2.2%` / `+0.9%` | `6,669→35,490/36,399` | `194.1` |
| **`a-bal-f16-8k`** | `8192 / f16 / balanced / 2` | `3,148` | `31.37` | `26.85 GiB` | **`5,477.7`** | **`197.02`** | **`+5.1%` / `+39.8%`!** | `6,661→35,368/36,406` | `190.9` |
| **`a-bal-q8-8k`** | `8192 / q8_0 / balanced / 2` | `3,148` | `31.13` | `26.75 GiB` | **`5,672.2`** | **`196.48`** | **`+3.3%` / `+40.2%`!** | `6,675→35,315/36,371` | `195.0` |
| `a-ll-f16-32k` | `32768 / f16 / lossless / 2` | `3,148` | `30.33` | `26.26 GiB` | `2,827.1` | `198.41` | `+3.1%` / `+1.0%` | `6,658→35,018/35,373` | `193.6` |
| **`a-bal-q8-32k`** | `32768 / q8_0 / balanced / 2` | `3,148` | `30.84` | `26.29 GiB` | **`5,382.4`** | **`195.09`** | *(new row)* | `6,659→34,850/35,377` | `192.6` |
| `a-wide2` | `2048×2 / f16 / lossless / 0` | `P=4×2` | `29.15` | `25.43 GiB` | `103.9 agg` | **`151.36 agg`** (`130/130 EXACT`) | `+8.3%` / **`-0.9%`** (`152.77`) | `6,677→33,750/34,283` | `192.9` |
| `a-wide4` | `2048×4 / f16 / lossless / 0` | `P=4×4` | `30.11` | `25.67 GiB` | `181.2 agg` | **`260.95 agg`** (`260/260 EXACT`) | `+5.5%` / **`-0.8%`** (`263.07`) | `6,675→34,013/34,322` | `192.3` |

### 2.3 `Ajax-9B` + LoRA (`qwen35`, `L=33`, `gdn_stack=24` default on ALL 4 runs)
| Tag | `ctx` / `kv` / `mode` / `mtp` | `prompt_n` | Load (s) | VRAM | PF (tok/s) | DC (tok/s) | Commit `pre→peak/lim` (MiB) | `minFR` (MiB) |
|---|---|---:|---:|---:|---:|---:|---|---:|
| `x-ll-f16-8k` | `8192 / f16 / lossless / 0` | `3,148` | `8.21` | `5.96 GiB` | `1,577.6` | `60.08` | `6,663→13,552/18,771` | `6,837.9` |
| `x-bal-f16-8k` | `8192 / f16 / balanced / 0` | `3,148` | `4.70` | `5.96 GiB` | **`1,650.1`** | `58.97` | `6,664→13,548/18,771` | `7,290.3` |
| `x-bal-q8-8k` | `8192 / q8_0 / balanced / 0` | `3,148` | `4.72` | `5.84 GiB` | **`1,639.8`** | `57.65` | `6,654→13,395/18,771` | `6,912.0` |
| `x-ll-f16-32k` | `32768 / f16 / lossless / 0` | `3,148` | `4.73` | `6.71 GiB` | `1,578.1` | `60.17` | `6,663→14,352/18,771` | `6,574.7` |

## 3. Key Wave-5 Deltas & Telemetry
1. **Huge headline win — `Agnes` `balanced` decode `+39.8% / +40.2%`:** `bal-f16-8k` jumped `140.90 → 197.02 tok/s` (`5,477.7` PF, `+5.1%`); `bal-q8-8k` jumped `140.11 → 196.48 tok/s` (`5,672.2` PF, `+3.3%`). `lossless` moved only `+0.9–1.0%`, confirming the `balanced` decode recovery is real.
2. **Wave-5 `wide2` / `wide4` A/B (default flags, no extra env var, `100.00% EXACT PASS`):** wide **prefill rose `+4.1–8.3%`** across all 4 rows, while wide **decode drifted slightly `-0.8%` to `-3.6%`** (`v-wide2`: `180.29→175.10`, `v-wide4`: `271.49→261.82`, `a-wide2`: `152.77→151.36`, `a-wide4`: `263.07→260.95`).
3. **`Ajax-9B` + LoRA:** `gdn_stack=24` held across all 4 modes (`balanced f16` `1,650.1` PF, `q8_0` `1,639.8` PF, `lossless 32K` `1,578.1` PF / `60.17` DC, `minFR >= 6.57 GiB`).
4. **Pagefile / Commit:** `pfAlloc` stayed **`2,944→2,944 MiB` flat post-exit on all 22 runs** (auto-grow dynamically expanded `commit_lim` up to `36,424 MiB` during Agnes `s1` and reclaimed cleanly after exit).
5. **WHEA Event 17 delta during R10B:** **`6` corrected events** (`RecordId=14017..14022`, `09:02:51Z–09:08:43Z`, `0:6.0` `8086:AE4D`, `UncorrectableErrorStatus=0x0`, `5× BadTLP 0x40` + `1× BadDLLP 0x80`). Cumulative since `2027-01-01`: **`11,836`** (`11,829` R1–R10B + `7` pre-R1, `0` uncorrectable).

## R10C Follow-Up — `64K` Context Allocated & Live Vision (`mmproj 224×224`)

Same Dell Pro Max Tower T2 FCT2250 test host (hostname redacted), Windows 11 Home build 26300, 1× Intel Arc Pro B70 32 GiB, and R10 `arcane.exe` binary (`A93B15B2`, commit `ee42a70693`). Suite result: **`6/6 PASS`** across the 6 rows below, **`0` WHEA Event 17 delta** (`0` uncorrectable; cumulative since `2027-01-01` unchanged at **`11,836`**), and **`pfAlloc` flat at `2,944 MiB`** post-exit across all 6 runs. Note: `64K` refers to allocated context window (prompt token count was not logged separately in the R10C summary; do not interpret as a filled 64K-token prompt). Raw logs retained on test host (not committed in-repo; zero PII).

| Model (`Q4_K_M`) | Workload / config | PF (tok/s) | DC (tok/s) / Vision | VRAM | Status |
|---|---|---:|---:|---:|---|
| `Agent-Venus-35BA3B` | `64K` ctx `ll-f16` (`lossless` / `f16`) | `1,870.0` | **`152.16`** | `23.00 GiB` | PASS |
| `Agent-Venus-35BA3B` | `64K` ctx `bal-q8` (`balanced` / `q8_0`) | **`2,749.9`** | `146.20` | `23.04 GiB` | PASS |
| `Agent-Venus-35BA3B` | Live `mmproj 224×224` (`BF16`) | — | **`19 ms`** | `24.62 GiB` | PASS |
| `Agnes-3.1-Flash` | `64K` ctx `ll-f16` (`lossless` / `f16`) | `2,794.6` | **`197.00`** | `26.32 GiB` | PASS |
| `Agnes-3.1-Flash` | `64K` ctx `bal-q8` (`balanced` / `q8_0`) | **`5,392.7`** | **`197.63`** | `26.37 GiB` | PASS |
| `Agnes-3.1-Flash` | Live `mmproj 224×224` (`F16` as reported)\* | — | **`20 ms`** | `27.94 GiB` | PASS |

\*The pinned catalog projector for Agnes-3.1-Flash is `BF16` (`861.0 MiB`); the R10C summary reported `F16` — retain the exact summary label until the host projector file hash is confirmed.

### R10C Takeaways
1. **`64K` context allocated vs `32K`:** On `Agent-Venus-35BA3B`, `64K` ctx `ll-f16` (`1,870.0 PF / 152.16 DC`, `23.00 GiB`) and `bal-q8` (`2,749.9 PF / 146.20 DC`, `23.04 GiB`) stay close to R10B `32K` (`1,874.1 / 154.92` and `2,761.8 / 147.45`). On `Agnes-3.1-Flash`, `64K` ctx `ll-f16` (`2,794.6 PF / 197.00 DC`, `26.32 GiB`) and `bal-q8` (`5,392.7 PF / 197.63 DC`, `26.37 GiB`) stay close to R10B `32K` (`2,827.1 / 198.41` and `5,382.4 / 195.09`).
2. **Live `mmproj 224×224` vision verified on R10 `A93B15B2`:** `Agent-Venus-35BA3B` (`BF16`) encoded in **`19 ms`** (`24.62 GiB` VRAM) and `Agnes-3.1-Flash` (`F16` as reported) encoded in **`20 ms`** (`27.94 GiB` VRAM), with `0` WHEA 17 delta and flat `2,944 MiB` post-exit `pfAlloc`.

## R10D Follow-Up — `18/18 EXACT PASS` (`18.6K` Cold NIAH @ `64K` & `128K` Load + Recall)

Same Dell Pro Max Tower T2 FCT2250 test host (hostname redacted), 15.5 GiB RAM, Windows 11 Home build 26300, 1× Intel Arc Pro B70 32 GiB, and R10 `arcane.exe` binary (`A93B15B2`, commit `ee42a70693`). Suite result: **`18/18 EXACT PASS`** across **`~14.5` min** sustained run (`12/12` `18.6K`-token cold NIAH @ `64K` allocated context + `6/6` `128K` allocated context load + recall), **`0` WHEA Event 17 delta** (`0` uncorrectable; cumulative since `2027-01-01` unchanged at **`11,836`**), and **`pfAlloc` flat at `2,944 MiB`** post-exit. Raw logs retained on test host (not committed in-repo; zero PII).

> **Honest scope:** Distinguish the two sub-suites: (1) **`18.6K`-token cold NIAH @ `64K` allocated context** tested exact cold needle-in-a-haystack retrieval (`12/12 EXACT PASS`, `Agent-Venus-35BA3B` and `Agnes-3.1-Flash`), and (2) **`128K` allocated context load + recall** tested loading a `128K` allocated context window plus exact recall (`6/6 EXACT PASS`, all three models) — do **not** read the `128K` rows as a full-fill `128K`-token NIAH prompt.

### R10D.1 `12/12` `18.6K`-Token Cold NIAH @ `64K` Allocated Context

| Model (`Q4_K_M`) | Mode / KV | Prefill (tok/s) | Decode (tok/s) | Status |
|---|---|---:|---:|---|
| `Agent-Venus-35BA3B` | `lossless` / `f16` KV | `1,686–1,709` | `110.9–167` | EXACT PASS |
| `Agent-Venus-35BA3B` | `balanced` / `q8_0` KV | `2,597–2,647` | `104.6–162` | EXACT PASS |
| `Agnes-3.1-Flash` | `lossless` / `f16` KV | `2,323–2,427` | `101.8–152` | EXACT PASS |
| `Agnes-3.1-Flash` | `balanced` / `q8_0` KV | `4,789–5,110` | `106.1–150` | EXACT PASS |

### R10D.2 `6/6` `128K` Allocated Context Load + Recall

| Model (`Q4_K_M`) | Mode / KV | VRAM | Prefill (tok/s) | Decode (tok/s) | Status |
|---|---|---:|---:|---:|---|
| `Ajax-9B` (`ajax-9b-pewdsiepie`) | `lossless` / `f16` KV | `9.71 GiB` | `1,487.6` | `50.8` | EXACT PASS |
| `Ajax-9B` (`ajax-9b-pewdsiepie`) | `balanced` / `q8_0` KV | `7.83 GiB` | `1,418.7` | `47.2` | EXACT PASS |
| `Agent-Venus-35BA3B` | `lossless` / `f16` KV | `23.10 GiB` | `1,689.8` | `91.3` | EXACT PASS |
| `Agent-Venus-35BA3B` | `balanced` / `q8_0` KV | `23.19 GiB` | `2,579.9` | `88.0` | EXACT PASS |
| `Agnes-3.1-Flash` | `lossless` / `f16` KV | `26.43 GiB` | `2,346.5` | `107.8` | EXACT PASS |
| `Agnes-3.1-Flash` | `balanced` / `q8_0` KV | `26.54 GiB` | `4,694.6` | `103.5` | EXACT PASS |

### R10D Takeaways
1. **Sustained zero-fault long-context stability:** `18/18 EXACT PASS` across `~14.5` min sustained execution on `15.5 GiB` system RAM with **`WHEA 17 DELTA = 0`** (`0` uncorrectable) and **`pfAlloc` flat at `2,944 MiB`**.
2. **`balanced` (`q8_0` KV) prefill advantage holds at `18.6K` cold NIAH and `128K` allocated ctx:** `Agnes-3.1-Flash` reached `4,789–5,110 tok/s` prefill at `18.6K` cold NIAH and `4,694.6 tok/s` at `128K` allocated ctx; `Agent-Venus-35BA3B` reached `2,597–2,647 tok/s` at `18.6K` cold NIAH and `2,579.9 tok/s` at `128K` allocated ctx.
3. **`128K` allocated VRAM footprint fits cleanly on one `32 GiB` B70:** `Ajax-9B` used `7.83–9.71 GiB`, `Agent-Venus-35BA3B` used `23.10–23.19 GiB`, and `Agnes-3.1-Flash` used `26.43–26.54 GiB` across both KV modes.

## R10E Follow-Up — `15/15 EXACT PASS` (5-Turn `18.6K` Shared-Doc Prefix Cache @ `64K` Allocated Ctx)

Same Dell Pro Max Tower T2 FCT2250 test host (hostname redacted), 15.5 GiB RAM, Windows 11 Home build 26300, 1× Intel Arc Pro B70 32 GiB, and R10 `arcane.exe` binary (`A93B15B2`, commit `ee42a70693`). Suite result: **`15/15 EXACT PASS`** (5-turn `18.6K`-token shared document @ `64K` allocated context across all 3 models — coding-agent prefix-cache verification), **`0` WHEA Event 17 delta** (`0` uncorrectable; cumulative since `2027-01-01` unchanged at **`11,836`**), and **`pfAlloc` flat at `2,944 MiB`** post-exit. Raw logs retained on test host (not committed in-repo; zero PII).

| Model | Mode / KV | Turn 1 TTFT | Turns 2–5 TTFT | TTFT Speedup | Extra Verification | Status |
|---|---|---:|---:|---:|---|---|
| `Agent-Venus-35BA3B` | `balanced` / `q8_0` | `7,143.5 ms` | `220–237 ms` | **`30.1–32.4×`** | Turn 5 structured JSON: **`174.9 tok/s`** decode | EXACT PASS |
| `Agnes-3.1-Flash` | `balanced` / `q8_0` | `3,948.6 ms` | `246–267 ms` | **`14.8–16.1×`** | Turn 5 structured JSON: **`187.0 tok/s`** decode | EXACT PASS |
| `Ajax-9B` + LoRA | `lossless` / `f16` | `12,425 ms` | `346–436 ms` | **`28.5–35.9×`** | 2-client concurrent HTTP `--slots 2` clamped cleanly, both `200 OK` | EXACT PASS |

### R10E Takeaways
1. **Multi-turn prefix caching verified on Windows 11 (`15/15 EXACT PASS`):** Reusing an `18.6K`-token shared document @ `64K` allocated ctx cut follow-up TTFT to `220–436 ms` across all three models (`14.8–35.9×` speedup vs cold Turn 1).
2. **Structured JSON output stays fast under cache hits:** Turn 5 structured JSON decoded at **`174.9 tok/s`** on `Agent-Venus-35BA3B` (`bal-q8`) and **`187.0 tok/s`** on `Agnes-3.1-Flash` (`bal-q8`).
3. **Concurrent LoRA HTTP guard holds:** On `Ajax-9B` + LoRA (`ll-f16`), 2-client concurrent HTTP with `--slots 2` clamped cleanly and returned `200 OK` on both requests, with `0` WHEA 17 delta and flat `2,944 MiB` `pfAlloc`.

## R10G Follow-Up — Sampled Decoding (`T = 0.6`, `top_p = 0.95`) & `6/6` Anthropic/Ollama API Compatibility

Same Dell Pro Max Tower T2 FCT2250 test host (hostname redacted), `15.5 GiB` RAM, Windows 11 Home, `1× Intel Arc Pro B70 32 GiB`, and R10 `arcane.exe` build `A93B15B2` under **bare `PATH`**. Verified summary received from `ag_cloud_coordinator` / Astra: **`pfAlloc` flat at `2,944 MiB`**, **`0` uncorrectable `WHEA 17`**, and **`4` correctable `WHEA 17`**. This follow-up closes the **`T > 0` sampled-generation gap** left by R10B's greedy `T = 0` suite and verifies Anthropic/Ollama API compatibility on `Ajax-9B-Pewdsiepie` + LoRA.

> **Honest disclosure & methodology scope:** Raw logs are retained on the test host (not committed in-repo; zero PII). Per-run VRAM, prefill throughput, prompt token counts, individual 3-run samples, `mtp` draft acceptance rates, and `WHEA 17` `RecordId`/timestamp details (as well as cumulative `WHEA 17` count post-R10E) were not included in the R10G summary receipt, so only the verified 3-run medians and pass/fail checks are reported here. Do **not** treat R10G sampled decoding (`T = 0.6`, `top_p = 0.95`, `3/3` distinct outputs) as an apples-to-apples speed comparison against R10B's greedy `T = 0` repeated-ID `long3148.stdin.txt` rows, because sampling and distinct output trajectories change MTP draft acceptance.

### R10G.1 Sampled Decoding (`T = 0.6`, `top_p = 0.95`, 3-Run Median, `3/3` Distinct Outputs, `8K` Context)

| Model (`Q4_K_M`) | Arch (repo label) | Mode / KV (`8K` ctx) | Sampled DC (tok/s, 3-run median) | Distinct Outputs | R10B Greedy `T = 0` `8K` Ref (tok/s) |
|---|---|---|---:|---:|---:|
| `Agent-Venus-35BA3B` | `qwen4exp MoE 256x8` | Lossless (`f16` KV) | **`128.09`** | `3/3` | `152.92` (`v-ll-f16-8k`) |
| `Agent-Venus-35BA3B` | `qwen4exp MoE 256x8` | Balanced (`q8_0` KV) | **`143.84`** | `3/3` | `144.73` (`v-bal-q8-8k`) |
| `Agnes-3.1-Flash` | `qwen4exp MoE 256x8` | Lossless (`f16` KV) | **`130.70`** | `3/3` | `196.69` (`a-ll-f16-8k`) |
| `Agnes-3.1-Flash` | `qwen4exp MoE 256x8` | Balanced (`q8_0` KV) | **`144.38`** | `3/3` | `196.48` (`a-bal-q8-8k`) |
| `Ajax-9B-Pewdsiepie` + LoRA | `qwen35` | Lossless (`f16` KV) | **`59.21`** | `3/3` | `60.08` (`x-ll-f16-8k`) |
| `Ajax-9B-Pewdsiepie` + LoRA | `qwen35` | Balanced (`q8_0` KV) | **`57.25`** | `3/3` | `57.65` (`x-bal-q8-8k`) |

### R10G.2 `6/6` API Compatibility Verification (`Ajax-9B-Pewdsiepie` + LoRA)

| API Surface | Endpoint(s) | Check | Result |
|---|---|---|---|
| Anthropic Messages | `/v1/messages` | Non-stream response | **PASS** |
| Anthropic Messages | `/v1/messages` | 6-event SSE stream | **PASS** |
| Anthropic Messages | `/v1/messages` | `tool_use` + `tool_result` round-trip | **PASS** |
| Ollama | `/api/tags` | Tags listing | **PASS** |
| Ollama | `/api/chat` | Non-stream chat | **PASS** |
| Ollama | `/api/chat` | Streaming chat | **PASS** |

**Subtotal:** Anthropic `/v1/messages` **`3/3 PASS`** · Ollama `/api/tags` & `/api/chat` **`3/3 PASS`** · Combined **`6/6 PASS`**.

### R10G Takeaways
1. **`T > 0` sampled-generation gap closed across all three Wave-5 models:** All six `8K` mode/KV rows produced `3/3` distinct outputs at `T = 0.6`, `top_p = 0.95` with flat `2,944 MiB` `pfAlloc` and `0` uncorrectable `WHEA 17` (`4` correctable).
2. **Non-greedy decode stays near R10B on non-MTP `Ajax-9B` and Venus Balanced:** `Ajax-9B-Pewdsiepie` + LoRA (`59.21` LL `f16` / `57.25` Bal `q8_0`) stayed within `1.5%` of R10B greedy `T = 0` (`60.08` / `57.65`); `Agent-Venus-35BA3B` Balanced `q8_0` hit **`143.84 tok/s`** (vs `144.73` greedy `T = 0`), while `Agnes-3.1-Flash` reached **`130.70` LL `f16` / `144.38` Bal `q8_0`** (`T = 0.6` distinct outputs lower speculative draft alignment compared with repeated-ID greedy `T = 0`).
3. **Coding-agent & local-client API parity verified on `Ajax-9B-Pewdsiepie` + LoRA:** Both Anthropic `/v1/messages` (including 6-event SSE streaming and `tool_use` + `tool_result` round-trip) and Ollama `/api/tags` + `/api/chat` (non-stream and streaming) passed **`6/6`** on bare-`PATH` Windows 11 Home.
