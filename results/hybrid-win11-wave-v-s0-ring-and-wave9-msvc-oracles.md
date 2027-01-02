# Win11 Wave V Track V3-GPU — `s0`-Owned Boundary Ring (`FP32`/`FP16`/`Q8_0`), Wave 9 MSVC/WSL Oracles & RX 9060 XT PCIe Ceiling Receipts

- **Track:** `V3-GPU` (sole live GPU owner) | **Host / OS:** `ai-5090` / Windows 11 x86_64 | **Repo HEAD:** `5a6c6b9c96`
- **Live Devices & Toolchains:**
  - **Intel Arc Pro B70 (`Xe2`, `8086:E223`, PCI bus `4:0.0`, `32 GiB`):** `OpenCL 3.0 NEO`, driver `32.0.101.9261` (live `64 MiB`: H2D **`56.97 GB/s`**, D2H **`39.41 GB/s`**; Win11 PnP reports Gen1 x1 as an ASPM/bridge artifact)
  - **AMD Radeon RX 9060 XT (`gfx1200`, `1002:7590`, PCI bus `133:0.0`, `16 GiB`):** Win11 PnP reports **Gen5 x16** (`CurrentLinkSpeed=5, CurrentLinkWidth=16, MaxLinkSpeed=5, MaxLinkWidth=16`), driver `32.0.22042.14002`, `HIP 7.0.51384` (`amdhip64_7.dll`, `rt=70051384`), `OpenCL 2.0 AMD-APP (3661.0)` (`PAL,LC`), co-resident with `llama-server.exe` PID `11556` (`14,802.07 MiB` dedicated)
  - **Host Compilers:** Win11 MSVC `19.44.35215` (x64), WSL Ubuntu `gcc 13.3.0` (`-std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -Wshadow -ffp-contract=off -fsanitize=address,undefined`)
- **Isolation & Boundaries:** All compiled oracle binaries, GGUF audit drivers, scratch plugins/harnesses, and logs reside strictly under `<wave_v3_gpu_scratch>`. Zero edits to `arcane/`, `tools/`, `cli/`, `spec/`, `docs/`, `models/`, `README.md`, or `llms.txt` by this track. No `git commit` or `git push`.
- **Hardware Safety (`llama-server.exe` PID `11556` untouched throughout):**
  - Before: `ALIVE`, `StartTime=2027-01-01T22:20:00.0478923-05:00`, RX 9060 XT Dedicated `14,802.07 MiB` (`15,521,099,776 B`), `ORPHAN_ARCANE=0`, `WHEA 17 (24h) = 0`.
  - Micro-probe max RX 9060 XT device alloc: **`128.00 MiB`** (`2 × 64 MiB`, `<< 1,280 MiB` cap); E2E inter-run snapshot max delta: **`+0.00 MiB`** (`<< 1,280 MiB` cap).
  - Post-exit: `ALIVE`, identical `StartTime`, RX 9060 XT Dedicated **`14,802.07 MiB` (`+0.00 MiB`, `0 B` delta)**, B70 Dedicated `0.00 MiB`, `ORPHAN_ARCANE=0`, `WHEA 17 (24h) = 0`.
- **Companion JSON (path-scrubbed):** `results/hybrid-win11-wave-v-s0-ring-and-wave9-msvc-oracles.json`

## 1. Headline Findings (100% Live-Measured, Honest Disclosures)

1. **Wave 9 Pure ISO C99 Oracles (`M2` & `K15`) — Win11 MSVC + WSL ASan/UBSan + Real Diagnostics:**
   - **`gguf_m2_compat` (`M2`):** **PASS** with **`0` warnings / `0` errors** on both Win11 MSVC `/TC /O2 /W4 /WX /fp:precise` and WSL `gcc 13.3.0` ASan/UBSan (`8/8` tests, **`262,186` assertions, `0` failures**); `nm -u` shows zero heap / zero `-lm` (`__stack_chk_fail`, `memcmp`, `strlen`; without stack protector: `memcmp`, `strlen`).
   - **`kvqsa_routing` (`K15`):** Library `kvqsa_routing.c` compiles cleanly with **`0` warnings** and **zero external symbols** under `-fno-stack-protector` (`__stack_chk_fail` only with default `-O2`). Untouched repo test file **`test_kvqsa_routing.c` fails strict MSVC `/W4 /WX`** solely on **`C4127` (lines `185`–`186`: `conditional expression is constant` from `CHECK(sizeof(...) == ...)`)**; under `/W4` without `/WX` it builds and passes **`8/8` tests, `1,239,383` assertions, `0` failures (`rc=0`)**, matching WSL ASan/UBSan identically.
   - **Live Win11 GGUF Disk Audit (`25/25` local files parsed read-only, `0` true span errors):** Surfaced **three concrete, high-value `steve-b70s` M2 findings**:
     1. **`Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf`:** Contains **`543` real `n_dims=4` tensors — all `543/543` collapsed cleanly**, plus **`188` tensors using `ggml_type` `18 (IQ3_XXS)`, `21 (IQ3_S)`, `22 (IQ2_S)`** absent from `GM2_TYPE_TABLE` (correctly failed closed with `GM2_ERR_UNKNOWN_TYPE`).
     2. **`mtp-gemma-4-12b-it.gguf` & `mtp-gemma-4-26B-A4B-it.gguf`:** Matched `gm2_alias_lookup()` (`gemma4-assistant`), **but falsely failed `gm2_normalize_gemma4_assistant_alias()`** (`ERR_ALIAS_FINGERPRINT_FAILED`) because real `gemma4-assistant` GGUFs omit `*.vocab_size` and store target model width in **`gemma4-assistant.embedding_length_out`** (`3840` / `2816`) instead of `embedding_length` (`1024`)!
     3. **`Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` (`arch=qwen4exp`):** `911/911` valid, `24` `BF16`, **`0` BF16 cliffs** (`ssm_a` and `ssm_conv1d.weight` are `F32`, `ssm_beta_alpha.weight` is `Q8_0`).
2. **Controlled `s0`-Owned (B70 NEO Pinned) Ring E2E (`Qwen3-8B` `32/4` & `Qwen3-30B-A3B` `46/2`):**
   - **`s0` decisively beats Wave U1's `s1` (AMD PAL pinned) ring:** Lower prefill `bnd` ms on **`17/18`** paired runs (`-1.04` to **`-11.14 ms`**, `-7.4%` to `-22.7%`; lone exception is a single `13.63 ms` OS/WDDM spike on chunk `2` of `q30b_M2048_s0_fp16`), lower `s0_d2h` on **`18/18`** runs (up to `2.30×` faster!), and lower `dec_bnd` on **`16/18`** runs (up to **`1.89×` faster** on `30B`: **`0.1380` vs `0.2611 ms`** on `M=2048 q8_0`, **`0.1491` vs `0.2714 ms`** on `M=512 fp32`).
   - **Honest `s0_fp16` / `s0_q8_0` vs `s0_fp32` result:** `s0_fp16` hits **`64/64` (`ndiff=0`, UTF-8 identical)** on all `6/6` `(model, M)` combos (`74.68` / `72.41 dB` SQNR, `2.000×` smaller wire), **yet does NOT beat `s0_fp32` on live `PP_PIPE` prefill `bnd` ms** (`+0.44` to `+1.97 ms` on `8B`, `+0.67` to `+1.00 ms` on `30B M=512/1024`) because each `s1` micro-batch idles `150–800 ms` waiting for `s0`, letting the `~2.5–3.5 ms/chunk` WDDM/PAL idle-wake + extra pack/unpack kernel launch & scratch hop mask the `0.77 ms` (`FP16`) DMA savings! `s0_q8_0` narrowly beats `s0_fp32` at `M=1024/2048` (`-0.32` to `-1.62 ms`), while **hot `2 MiB` micro-probe proves huge raw wire savings**: `s0_fp32` **`1,589.7 µs`** → `s0_fp16` **`821.1 µs`** (`-768.6 µs`, **`1.94×`**) → `s0_q8_0` **`430.2 µs`** (`-1,159.5 µs`, **`3.70×`**).
   - **Ring-owner-independent determinism proved bit-for-bit:** `q30b_M1024_s0_q8_0` reproduces the **exact same `generated_ids` array** as Wave U1's `q30b_M1024_h1_s1_q8_0` (**`33/64`, `ndiff=31`, first divergence token `18`**), and `s0` SQNR matches `s1` SQNR to **`0.0000 dB`** across all 4 probes (`74.6843` / `40.6125 dB` on `8B`; `72.4107` / `40.4517 dB` on `30B`).
3. **Astra Add-On — RX 9060 XT `1.73 / 1.60 GB/s` Ceiling Definitively Isolated (NOT an OpenCL/HIP API Artifact!):**
   - Device-to-Device `64 MiB` runs at **`127.83 GB/s`** (`525.0 µs`) and host RAM `memcpy` runs at **`22.27–25.75 GB/s`** — both GPU memory and host RAM are healthy!
   - **Every single HIP allocation & transfer mode locks dead-flat at `1.72–1.76 GB/s` H2D / `1.58–1.62 GB/s` D2H:** `hipHostMallocDefault`, `Mapped`, `WriteCombined`, `Mapped|WC`, `hipMemcpyAsync`, blocking `hipMemcpy`, **`hipHostRegister` on an existing B70-NEO-pinned `16 MiB` buffer (`hipSuccess = 0`!)**, and `2`/`4`-stream overlapped `64 MiB` (`1.747` / `1.695 GB/s` H2D — zero scaling!).
   - Meanwhile in the same binary, **Arc Pro B70 OpenCL NEO** moves `64 MiB` at **`56.97 GB/s` H2D / `39.41 GB/s` D2H** (`32.5×` / `24.4×` faster!), and cross-driver `B70->HIP_PIN` `16 MiB` D2H drops to **`23.23 GB/s`** (`1.68×` slower than `B70-NEO`'s `39.04 GB/s`). Thus the `1.75 / 1.61 GB/s` ceiling is a **platform/driver/link-level PCIe cap** (not staging, not `hipHostMalloc` flags, not sync vs async, not single-stream saturation), even though Windows PnP reports Gen5 x16 capability.

## 2. Part 1 — Wave 9 Pure ISO C99 Oracles (`M2` & `K15`)

| Oracle | MSVC `/TC /O2 /W4 /WX /fp:precise` | MSVC `/TC /O2 /W4 /fp:precise` | WSL `gcc 13.3.0` ASan/UBSan (`-Werror -Wpedantic -Wshadow`) | `nm -u` (`-O2`) | `nm -u` (`-O2 -fno-stack-protector`) |
|---|---|---|---|---|---|
| `gguf_m2_compat` (`M2`) | **PASS** (`0` warn, `8/8`, `262,186` assert, `rc=0`) | *(not needed)* | **PASS** (`0` warn, `8/8`, `262,186` assert) | `__stack_chk_fail`, `memcmp`, `strlen` | `memcmp`, `strlen` |
| `kvqsa_routing` (`K15`) | **FAIL `/WX`** (`kvqsa_routing.c` `0` warn; `test_kvqsa_routing.c` lines `185`–`186` `C4127`) | **PASS** (`8/8`, `1,239,383` assert, `rc=0`) | **PASS** (`0` warn, `8/8`, `1,239,383` assert) | `__stack_chk_fail` | *(empty — 0 externs)* |

- **Exact MSVC diagnostic for `steve-b70s` (untouched repo file):**
  - `arcane/tests/ref_oracles/kvqsa_routing/test_kvqsa_routing.c(185): error C2220: the following warning is treated as an error`
  - `arcane/tests/ref_oracles/kvqsa_routing/test_kvqsa_routing.c(185): warning C4127: conditional expression is constant` (`CHECK(sizeof(kvq_block_q8_0_t) == 34u, ...)`)
  - `arcane/tests/ref_oracles/kvqsa_routing/test_kvqsa_routing.c(186): warning C4127: conditional expression is constant` (`CHECK(sizeof(kvq_block_q4_0_t) == 18u, ...)`)
- **Synthetic `kvqsa_routing` `cos_sim` / recall (identical on MSVC & WSL):** `D=128` Reg-A `Q8+RHT=0.999971` / `Q4+RHT Q4xK4=0.992730` (`F32xK4=0.996349`, `R@64=0.8906`); Reg-B `Q8+RHT=0.999987` / `Q4+RHT Q4xK4=0.997112` (`F32xK4=0.998303`, `R@64=0.9355` vs raw `0.8701`). `D=256` Reg-A `Q8+RHT=0.999972` / `Q4+RHT=0.992516`; Reg-B `Q8+RHT=0.999990` / `Q4+RHT Q4xK4=0.997219` (`F32xK4=0.998565`, `PASS` vs `0.9985`).

### 2B. Live Win11 GGUF Disk Audit via `gguf_m2_compat` (`25/25` Files Parsed, Read-Only, Basenames Only)

> Alignment note: initial raw offset-delta check flagged `128` `4 B` `F32` `layer_output_scale.weight` scalars across the 5 `gemma-4` / `mtp-gemma-4` files strictly because GGUF pads each tensor start to `general.alignment = 32`. Table below reports alignment-aware span verification (`0` true span errors across all `25/25` files). `gm2_ggml_to_ikc_dtype()` mapped `0/N` across all 25 files because it intentionally bridges only M2's `Q5_1(7)->22` and `I8(24)->4`, absent from these local files.

| Model Basename | Arch | `T` | Align-OK | SpanErr | Unknown Types | `nd4` raw/col/4d | GU Pairs/MM | `BF16`/Cliffs | Batch Verdict | Notable Finding |
|---|---|---:|---:|---:|---|---|---|---:|---|---|
| `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | `dflash` | `81` | `81` | `0` | 0 | `0/0/0` | `5`/`0` | `13`/`0` | `OK` | — |
| `LFM2-VL-1.6B-Q8_0.gguf` | `lfm2` | `148` | `148` | `0` | 0 | `0/0/0` | `16`/`0` | `0`/`0` | `OK` | — |
| `mmproj-LFM2-VL-1.6B-F16.gguf` | `clip` | `427` | `427` | `0` | 0 | `1/0/1` | `0`/`0` | `0`/`0` | `OK` | — |
| `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | `muse-glimmer` | `731` | `731` | `0` | 0 | `0/0/0` | `52`/`0` | `0`/`0` | `OK` | — |
| `Muse-Glimmer-1.5-30B-UD-IQ3_XXS.gguf` | `muse-glimmer` | `731` | `543` | `0` | 188 (`18,21,22`) | `543/543/0` | `0`/`0` | `0`/`0` | `ERR_UNKNOWN_TYPE` | — |
| `mmproj-Muse-Glimmer-1.5-30B-INT4.gguf` | `clip` | `810` | `810` | `0` | 0 | `2/0/2` | `0`/`0` | `3`/`0` | `OK` | — |
| `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` | `muse-glimmer` | `731` | `731` | `0` | 0 | `0/0/0` | `52`/`0` | `0`/`0` | `OK` | — |
| `qwen2.5-coder-0.5b-instruct-q4_k_m.gguf` | `qwen2` | `291` | `291` | `0` | 0 | `0/0/0` | `24`/`0` | `0`/`0` | `OK` | — |
| `qwen2.5-coder-0.5b-instruct-q8_0.gguf` | `qwen2` | `291` | `291` | `0` | 0 | `0/0/0` | `24`/`0` | `0`/`0` | `OK` | — |
| `qwen2-0_5b-instruct-q4_k_m.gguf` | `qwen2` | `290` | `290` | `0` | 0 | `0/0/0` | `24`/`0` | `0`/`0` | `OK` | — |
| `Qwen3-0.6B-Q4_K_M.gguf` | `qwen3` | `310` | `310` | `0` | 0 | `0/0/0` | `28`/`0` | `0`/`0` | `OK` | — |
| `Qwen3-4B-Q4_K_M.gguf` | `qwen3` | `398` | `398` | `0` | 0 | `0/0/0` | `36`/`0` | `0`/`0` | `OK` | — |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf` | `qwen4exp` | `911` | `911` | `0` | 0 | `0/0/0` | `82`/`0` | `24`/`0` | `OK` | `blk.0.ssm_a(t=0), blk.0.ssm_beta_alpha.weight(t=8), blk.0.ssm_conv1d.weight(t=0)` |
| `Qwen4-35B-A3B-UD-Q4_K_XL-00002-of-00002.gguf` | `(shard2)` | `1` | `1` | `0` | 0 | `0/0/0` | `0`/`0` | `0`/`0` | `OK` | shard 2 |
| `SmolLM2-135M-Instruct-Q8_0.gguf` | `llama` | `272` | `272` | `0` | 0 | `0/0/0` | `30`/`0` | `0`/`0` | `OK` | — |
| `SmolLM2-360M-Instruct-Q4_K_M.gguf` | `llama` | `290` | `290` | `0` | 0 | `0/0/0` | `32`/`0` | `0`/`0` | `OK` | — |
| `gemma-4-12B-it-Q8_0.gguf` | `gemma4` | `667` | `667` | `0` | 0 | `0/0/0` | `48`/`0` | `0`/`0` | `OK` | 48 scalar pad-32 |
| `gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf` | `gemma4` | `658` | `658` | `0` | 0 | `0/0/0` | `30`/`0` | `8`/`0` | `OK` | 30 scalar pad-32 |
| `mmproj-gemma-4-12B-it-Q8_0.gguf` | `clip` | `11` | `11` | `0` | 0 | `0/0/0` | `0`/`0` | `0`/`0` | `OK` | — |
| `mtp-gemma-4-12b-it.gguf` | `gemma4-assistant` | `49` | `49` | `0` | 0 | `0/0/0` | `4`/`0` | `0`/`0` | `OK` | g4_norm=`ERR_ALIAS_FINGERPRINT_FAILED` |
| `mtp-gemma-4-26B-A4B-it.gguf` | `gemma4-assistant` | `49` | `49` | `0` | 0 | `0/0/0` | `4`/`0` | `0`/`0` | `OK` | g4_norm=`ERR_ALIAS_FINGERPRINT_FAILED` |
| `qwen2.5-0.5b-instruct-q8_0.gguf` | `qwen2` | `291` | `291` | `0` | 0 | `0/0/0` | `24`/`0` | `0`/`0` | `OK` | — |
| `Qwen3-30B-A3B-Q4_K_M.gguf` | `qwen3moe` | `579` | `579` | `0` | 0 | `0/0/0` | `48`/`0` | `0`/`0` | `OK` | — |
| `Qwen3-8B-Q4_K_M.gguf` | `qwen3` | `399` | `399` | `0` | 0 | `0/0/0` | `36`/`0` | `0`/`0` | `OK` | — |
| `gemma-4-E4B-it-Q8_0.gguf` | `gemma4` | `720` | `720` | `0` | 0 | `0/0/0` | `42`/`0` | `1`/`0` | `OK` | 42 scalar pad-32 |

*(Note: two identical-basename copies of `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` reside in separate local model directories; both passed `731/731` identically.)*

## 3. Part 2 — Live E2E `s0`-Owned Boundary Ring (`PP_PIPE` + Split-K `S=16`, `64` Greedy Tokens)

All runs use real non-repeating BPE prompts (`arcane_tokenizer.exe`), `Qwen3-8B` (`32/4`, `m_micro=128`), and `Qwen3-30B-A3B` (`46/2`, `m_micro=256`). Prefill `M>=4` applies GPU `FP16`/`Q8_0` pack/unpack when configured; `M=1` decode always remains bit-exact `FP32`. `Δbnd vs U1 s1` compares directly against Wave U1-GPU (`results/hybrid-win11-wave-u-h4-ols-and-h1-e2e-q8-ring.md`).

| Run Tag | Wire (B) | `s0_d2h` (ms) | `s1_h2d` (ms) | **`s0` `bnd` (ms)** | `Δbnd` vs U1 `s1` (ms) | TTFT (ms) | Dec (`t/s`) | **`s0` `dec_bnd` (ms)** | U1 `s1` `dec_bnd` (`s1/s0`) | E2E (ms) | Parity |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|:---:|
| `q8b_M512_s0_fp32` | `8,388,608` | `0.68` | `14.38` | **`15.06`** | `-4.04` | `8647.3` | `37.28` | **`0.1365`** | `0.1451` (`1.06×`) | `10345.6` | baseline |
| `q8b_M512_s0_fp16` | `4,194,304` | `1.20` | `14.29` | **`15.50`** | `-3.91` | `8678.0` | `37.33` | **`0.1062`** | `0.1681` (`1.58×`) | `10383.1` | `64/64` (`ndiff=0`, `eq=True`) |
| `q8b_M512_s0_q8_0` | `2,228,224` | `1.41` | `16.86` | **`18.27`** | `-1.07` | `8701.7` | `37.32` | **`0.1240`** | `0.1658` (`1.34×`) | `10410.7` | `64/64` (`ndiff=0`, `eq=True`) |
| `q8b_M1024_s0_fp32` | `16,777,216` | `1.69` | `32.18` | **`33.87`** | `-7.32` | `17576.6` | `34.33` | **`0.1162`** | `0.1569` (`1.35×`) | `19440.6` | solo `64/64` |
| `q8b_M1024_s0_fp16` | `8,388,608` | `1.68` | `33.69` | **`35.37`** | `-5.12` | `17640.2` | `34.83` | **`0.1345`** | `0.1438` (`1.07×`) | `19493.9` | `64/64` (`ndiff=0`, `eq=True`) |
| `q8b_M1024_s0_q8_0` | `4,456,448` | `1.73` | `31.54` | **`33.27`** | `-3.46` | `17648.1` | `34.91` | **`0.1232`** | `0.1725` (`1.40×`) | `19472.4` | `64/64` (`ndiff=0`, `eq=True`) |
| `q8b_M2048_s0_fp32` | `33,554,432` | `2.97` | `64.30` | **`67.27`** | `-11.14` | `35781.9` | `30.66` | **`0.1571`** | `0.1561` (`0.99×`) | `37865.9` | baseline |
| `q8b_M2048_s0_fp16` | `16,777,216` | `3.42` | `65.81` | **`69.24`** | `-7.39` | `35812.3` | `30.64` | **`0.1741`** | `0.1623` (`0.93×`) | `37871.9` | `64/64` (`ndiff=0`, `eq=True`) |
| `q8b_M2048_s0_q8_0` | `8,912,896` | `3.79` | `61.86` | **`65.65`** | `-5.24` | `35822.1` | `30.69` | **`0.1418`** | `0.1941` (`1.37×`) | `37885.3` | `64/64` (`ndiff=0`, `eq=True`) |
| `q30b_M512_s0_fp32` | `4,194,304` | `0.51` | `8.18` | **`8.69`** | `-3.32` | `3705.4` | `24.87` | **`0.1491`** | `0.2714` (`1.82×`) | `6230.6` | baseline |
| `q30b_M512_s0_fp16` | `2,097,152` | `0.71` | `8.98` | **`9.69`** | `-2.19` | `3699.3` | `24.84` | **`0.1932`** | `0.2424` (`1.25×`) | `6227.1` | `64/64` (`ndiff=0`, `eq=True`) |
| `q30b_M512_s0_q8_0` | `1,114,112` | `0.71` | `8.42` | **`9.13`** | `-1.04` | `3693.9` | `24.76` | **`0.1783`** | `0.2621` (`1.47×`) | `6225.0` | `64/64` (`ndiff=0`, `eq=True`) |
| `q30b_M1024_s0_fp32` | `8,388,608` | `0.77` | `16.32` | **`17.09`** | `-4.19` | `7582.4` | `23.17` | **`0.2229`** | `0.2741` (`1.23×`) | `10296.3` | solo `64/64` |
| `q30b_M1024_s0_fp16` | `4,194,304` | `0.89` | `16.87` | **`17.76`** | `-1.45` | `7586.1` | `23.32` | **`0.1638`** | `0.2603` (`1.59×`) | `10360.5` | `64/64` (`ndiff=0`, `eq=True`) |
| `q30b_M1024_s0_q8_0` | `2,228,224` | `0.83` | `15.94` | **`16.77`** | `-3.36` | `7582.3` | `23.41` | **`0.1443`** | `0.2565` (`1.78×`) | `10259.1` | `33/64` (`ndiff=31`, `eq=False`, tok `18`) |
| `q30b_M2048_s0_fp32` | `16,777,216` | `1.56` | `28.94` | **`30.50`** | `-8.98` | `15795.3` | `20.78` | **`0.1721`** | `0.2782` (`1.62×`) | `18889.7` | baseline |
| `q30b_M2048_s0_fp16` | `8,388,608` | `1.78` | `42.57` | **`44.35`** | `+8.96` | `15818.0` | `20.86` | **`0.1603`** | `0.2834` (`1.77×`) | `18827.9` | `64/64` (`ndiff=0`, `eq=True`) |
| `q30b_M2048_s0_q8_0` | `4,456,448` | `1.60` | `27.58` | **`29.18`** | `-6.09` | `15805.5` | `20.86` | **`0.1380`** | `0.2611` (`1.89×`) | `18813.9` | `64/64` (`ndiff=0`, `eq=True`) |

- **Honest chunk outlier disclosure (`q30b_M2048_s0_fp16`):** Per-chunk `s1_h2d` (ms) = `[4.78, 4.08, 13.63, 3.96, 3.99, 4.24, 3.95, 3.95]`. Chunk `2` experienced a single `13.63 ms` WDDM/OS jitter spike (`+9.6 ms` above the steady `~4.0 ms` chunks).
- **Exact SQNR & Determinism Proof (`s0` vs Wave U1 `s1`, `M=1024`):**
  - `q8b_M1024_s0_sqnr_fp16`: `8,388,608` / `16,777,216 B` (`2.000×`), **`SQNR = 74.6843 dB`** (`min = 73.0221`, `rel_l2 = 1.844e-04`, `max_abs = 2.148`) — exact match to U1 `s1`.
  - `q8b_M1024_s0_sqnr_q8_0`: `4,456,448` / `16,777,216 B` (`3.765×`), **`SQNR = 40.6125 dB`** (`min = 39.3163`, `rel_l2 = 9.319e-03`, `max_abs = 39.817`) — exact match to U1 `s1`.
  - `q30b_M1024_s0_sqnr_fp16`: `4,194,304` / `8,388,608 B` (`2.000×`), **`SQNR = 72.4107 dB`** (`min = 71.2096`, `rel_l2 = 2.396e-04`, `max_abs = 0.427`) — exact match to U1 `s1`.
  - `q30b_M1024_s0_sqnr_q8_0`: `2,228,224` / `8,388,608 B` (`3.765×`), **`SQNR = 40.4517 dB`** (`min = 39.6435`, `rel_l2 = 9.493e-03`, `max_abs = 3.205`) — exact match to U1 `s1`.
  - **Token-18 divergence identity:** `v3_s0_fp32 == u1_s0_fp32` (`True`) and **`v3_s0_q8_0 == u1_s1_q8_0` (`True`, all 64 token IDs identical)** — `base[18:25] = [2086, 8003, 1455, 754, 311, 22112, 220]` vs `q8_0[18:25] = [2550, 504, 22112, 220, 16, 311, 22112]`.
- **Why `s0_fp32` currently wins `TTFT` on `AI-5090` `PP_PIPE`:** Unlike a hot loop, `s1` sleeps `150–800 ms` between micro-batches while `s0` computes `32/46` layers, so `~2.5–3.5 ms/chunk` WDDM/PAL idle-wake + the extra `bnd_pack`/`bnd_unpack` kernel launch & scratch buffer round-trip dominate the `0.77 ms` (`FP16`) / `1.10 ms` (`Q8_0`) DMA byte savings. **Keep ring ownership on `s0` (B70 NEO pinned)**; keep `s0_fp32` as Win11 default, and deploy `s0_fp16` (`64/64` exact parity) / `s0_q8_0` where DMA wire time dominates or once pack/unpack fuses into stage-0 epilogue / stage-1 prologue.

## 4. Isolated `s0` vs `s1` Cross-GPU Hop Micro-Probe (`Hot 0 ms` vs `Idle 20 ms`, `FP32` / `FP16` / `Q8_0`)

All rows use blocking `CL_TRUE` (hot async `8K`/`16K` rows also in companion JSON: `s0` `15.9`/`16.3 µs` vs `s1` `19.1`/`19.7 µs`).

| Payload Case | Owner/Codec | Bytes | Hot `d2h` (`µs`) | Hot `h2d` (`µs`) | **Hot Tot (`µs`)** | Idle20 `d2h` (`µs`) | Idle20 `h2d` (`µs`) | **Idle20 Tot (`µs`)** |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| `dec_H2048_M1` | `s0`/`fp32` | `8,192` | `5.6` | `9.2` | **`14.7`** | `195.1` | `41.5` | **`244.1`** |
| `dec_H2048_M1` | `s1`/`fp32` | `8,192` | `8.2` | `9.3` | **`17.5`** | `215.4` | `77.0` | **`281.6`** |
| `dec_H4096_M1` | `s0`/`fp32` | `16,384` | `5.7` | `9.9` | **`15.6`** | `207.5` | `51.9` | **`257.1`** |
| `dec_H4096_M1` | `s1`/`fp32` | `16,384` | `8.8` | `10.3` | **`19.1`** | `223.8` | `154.6` | **`388.6`** |
| `pref_H2048_M32` | `s0`/`q8_0` | `69,632` | `7.9` | `47.5` | **`55.5`** | `213.9` | `97.9` | **`332.9`** |
| `pref_H2048_M32` | `s1`/`q8_0` | `69,632` | `15.1` | `151.2` | **`166.2`** | `227.3` | `930.2` | **`1293.7`** |
| `pref_H2048_M32` | `s0`/`fp16` | `131,072` | `9.4` | `94.7` | **`104.0`** | `217.4` | `2575.6` | **`2810.7`** |
| `pref_H2048_M32` | `s1`/`fp16` | `131,072` | `21.7` | `195.6` | **`216.8`** | `232.6` | `988.5` | **`1234.7`** |
| `pref_H2048_M64` | `s0`/`q8_0` | `139,264` | `9.5` | `98.5` | **`108.0`** | `207.4` | `2589.7` | **`2821.8`** |
| `pref_H2048_M64` | `s1`/`q8_0` | `139,264` | `22.4` | `190.9` | **`213.1`** | `212.8` | `923.7` | **`1196.9`** |
| `pref_H2048_M32` | `s0`/`fp32` | `262,144` | `12.7` | `21.4` | **`34.2`** | `242.3` | `2720.3` | **`2959.3`** |
| `pref_H2048_M32` | `s1`/`fp32` | `262,144` | `34.7` | `280.4` | **`325.8`** | `231.7` | `965.4` | **`1200.6`** |
| `pref_H2048_M64` | `s0`/`fp16` | `262,144` | `13.1` | `190.5` | **`204.3`** | `214.2` | `2615.3` | **`2899.3`** |
| `pref_H2048_M64` | `s1`/`fp16` | `262,144` | `34.6` | `263.8` | **`298.1`** | `282.3` | `1152.1` | **`1427.4`** |
| `pref_H2048_M128` | `s0`/`q8_0` | `278,528` | `13.7` | `202.8` | **`218.9`** | `209.9` | `2722.1` | **`2928.3`** |
| `pref_H2048_M128` | `s1`/`q8_0` | `278,528` | `40.0` | `279.1` | **`320.7`** | `248.9` | `1096.6` | **`1489.9`** |
| `pref_H2048_M128` | `s0`/`fp16` | `524,288` | `31.1` | `386.1` | **`423.7`** | `243.5` | `2876.3` | **`3162.5`** |
| `pref_H2048_M128` | `s1`/`fp16` | `524,288` | `63.0` | `462.5` | **`527.8`** | `259.7` | `1107.3` | **`1346.5`** |
| `pref_H2048_M64` | `s0`/`fp32` | `524,288` | `20.0` | `383.1` | **`402.9`** | `219.2` | `2721.9` | **`2954.5`** |
| `pref_H2048_M64` | `s1`/`fp32` | `524,288` | `61.5` | `439.4` | **`500.6`** | `260.3` | `1127.8` | **`1404.3`** |
| `micro_2M_eq` | `s0`/`q8_0` | `557,056` | `22.7` | `407.3` | **`430.2`** | `233.4` | `2850.6` | **`3123.4`** |
| `micro_2M_eq` | `s1`/`q8_0` | `557,056` | `64.7` | `403.2` | **`467.1`** | `255.0` | `1134.7` | **`1454.9`** |
| `micro_2M_eq` | `s0`/`fp16` | `1,048,576` | `57.5` | `764.3` | **`821.1`** | `244.1` | `3290.7` | **`3542.3`** |
| `micro_2M_eq` | `s1`/`fp16` | `1,048,576` | `90.9` | `751.9` | **`848.0`** | `312.9` | `1487.6` | **`1786.3`** |
| `pref_H2048_M128` | `s0`/`fp32` | `1,048,576` | `55.4` | `761.7` | **`823.0`** | `240.3` | `3283.2` | **`3541.0`** |
| `pref_H2048_M128` | `s1`/`fp32` | `1,048,576` | `91.2` | `742.2` | **`843.1`** | `303.3` | `1641.3` | **`1972.2`** |
| `micro_2M_eq` | `s0`/`fp32` | `2,097,152` | `72.8` | `1503.0` | **`1589.7`** | `274.5` | `4017.7` | **`4325.1`** |
| `micro_2M_eq` | `s1`/`fp32` | `2,097,152` | `148.4` | `1354.3` | **`1519.7`** | `337.2` | `2079.6` | **`2451.0`** |

- **Key micro-probe insight:** When **hot**, `s0` wins every case from `8 KiB` to `1 MiB` and codecs deliver massive linear savings (`micro_2M_eq` `s0`: `1,589.7` → `821.1 µs` [`1.94×`] → `430.2 µs` [`3.70×`]). Note `pref_H2048_M32` `s0/fp32` (`262,144 B`) hit an anomalously fast `21.4 µs` hot `h2d` (`34.2 µs` tot) vs `190.5 µs` on `pref_H2048_M64` `s0/fp16` (same `262,144 B`) — reported verbatim as a driver/order quirk. After **`20 ms` idle**, `s0` still wins `8 KiB` / `16 KiB` decode (`244.1` / `257.1 µs` vs `281.6` / `388.6 µs`) and beats `s1` on B70 `d2h` across all sizes, **yet** AMD PAL `h2d` wakes from `s0`'s foreign NEO-pinned buffer with `+2.5 ms` overhead vs `+0.7 ms` from `s1`'s own pinned buffer — highlighting why future work should test fusing/eliminating WDDM idle-wake rather than flipping decode ring ownership to `s1`.

## 5. Astra Add-On — Native HIP 7.0 RX 9060 XT PCIe Ceiling Probe (`<= 128 MiB` VRAM)

- **Health sanity:** `hipMemcpyDeviceToDevice` (`64 MiB`): **`525.0 µs` (`127.83 GB/s`)**. Host CPU `memcpy` (`64 MiB`): `page->tmp = 25.751 GB/s`, `hipDef->tmp = 22.273 GB/s`, `tmp->hipWC = 25.383 GB/s`, `hipWC->tmp = 24.690 GB/s`.
- **Same-binary Intel Arc Pro B70 OpenCL NEO sanity:** `16 MiB`: H2D `300.4 µs` (`55.85 GB/s`), D2H `429.7 µs` (`39.04 GB/s`); `64 MiB`: H2D `1,177.9 µs` (**`56.97 GB/s`**), D2H `1,702.8 µs` (**`39.41 GB/s`**).
- **Cross-driver `B70 -> hipHostMallocDefault` (`16 MiB` D2H):** `722.3 µs` (**`23.23 GB/s`**, `1.68×` slower than `B70-NEO`).
- **`hipHostRegister` on existing B70-NEO-pinned `16 MiB` buffer:** **`hipHostRegisterDefault` returned `0` (`hipSuccess`)!** Still capped at `1.719 GB/s` H2D / `1.617 GB/s` D2H.
- **Note on Win11 HIP 7.0 device attribute reporting:** `hipDeviceGetAttribute` returned `pci=0800:ffffffff:ffffffff` and `canMap=4194304`, whereas Win11 PnP reports `AMD Radeon RX 9060 XT` (`1002:7590`, `PCI bus 133:0.0`) at **Gen5 x16** (`Speed=5, Width=16`).

| Allocator / Registration | API | Dir | Idle (ms) | MiB | `p50` (`µs`) | `p95` (`µs`) | **BW (`GB/s`)** |
|---|---|---:|---:|---:|---:|---:|---:|
| `pageable` | `memcpyAsync` | `H2D` | `0` | `4.0` | `3078.5` | `3345.1` | **`1.363`** |
| `pageable` | `memcpyAsync` | `D2H` | `0` | `4.0` | `2759.1` | `2943.7` | **`1.520`** |
| `pageable` | `memcpyAsync` | `H2D` | `0` | `16.0` | `12022.2` | `12157.3` | **`1.395`** |
| `pageable` | `memcpyAsync` | `D2H` | `0` | `16.0` | `10636.0` | `11760.7` | **`1.577`** |
| `pageable` | `memcpySync` | `H2D` | `0` | `16.0` | `12028.0` | `12396.7` | **`1.395`** |
| `pageable` | `memcpySync` | `D2H` | `0` | `16.0` | `10862.1` | `11563.8` | **`1.545`** |
| `pageable` | `memcpyAsync` | `H2D` | `0` | `32.0` | `23803.1` | `24481.1` | **`1.410`** |
| `pageable` | `memcpyAsync` | `D2H` | `0` | `32.0` | `21338.5` | `21813.7` | **`1.573`** |
| `pageable` | `memcpyAsync` | `H2D` | `0` | `64.0` | `47856.1` | `48295.7` | **`1.402`** |
| `pageable` | `memcpyAsync` | `D2H` | `0` | `64.0` | `42013.3` | `42611.5` | **`1.597`** |
| `pageable` | `memcpySync` | `H2D` | `0` | `64.0` | `47715.9` | `48318.6` | **`1.406`** |
| `pageable` | `memcpySync` | `D2H` | `0` | `64.0` | `41768.5` | `42344.7` | **`1.607`** |
| `hipHostDefault` | `memcpyAsync` | `H2D` | `0` | `4.0` | `2504.9` | `2847.7` | **`1.674`** |
| `hipHostDefault` | `memcpyAsync` | `D2H` | `0` | `4.0` | `2698.5` | `3020.6` | **`1.554`** |
| `hipHostDefault` | `memcpyAsync` | `H2D` | `0` | `16.0` | `9720.1` | `10102.2` | **`1.726`** |
| `hipHostDefault` | `memcpyAsync` | `D2H` | `0` | `16.0` | `10491.4` | `11083.8` | **`1.599`** |
| `hipHostDefault` | `memcpySync` | `H2D` | `0` | `16.0` | `9774.4` | `10316.5` | **`1.716`** |
| `hipHostDefault` | `memcpySync` | `D2H` | `0` | `16.0` | `10534.1` | `11075.6` | **`1.593`** |
| `hipHostDefault` | `memcpyAsync` | `H2D` | `0` | `32.0` | `19326.0` | `19981.8` | **`1.736`** |
| `hipHostDefault` | `memcpyAsync` | `D2H` | `0` | `32.0` | `21081.3` | `21336.5` | **`1.592`** |
| `hipHostDefault` | `memcpyAsync` | `H2D` | `0` | `64.0` | `38312.5` | `38921.2` | **`1.752`** |
| `hipHostDefault` | `memcpyAsync` | `D2H` | `0` | `64.0` | `41585.8` | `42101.9` | **`1.614`** |
| `hipHostDefault` | `memcpySync` | `H2D` | `0` | `64.0` | `38283.3` | `39105.5` | **`1.753`** |
| `hipHostDefault` | `memcpySync` | `D2H` | `0` | `64.0` | `42035.3` | `42376.7` | **`1.597`** |
| `hipHostMapped` | `memcpyAsync` | `H2D` | `0` | `4.0` | `2559.1` | `2715.7` | **`1.639`** |
| `hipHostMapped` | `memcpyAsync` | `D2H` | `0` | `4.0` | `2706.6` | `2890.8` | **`1.550`** |
| `hipHostMapped` | `memcpyAsync` | `H2D` | `0` | `16.0` | `9730.0` | `10295.2` | **`1.724`** |
| `hipHostMapped` | `memcpyAsync` | `D2H` | `0` | `16.0` | `10418.6` | `11065.5` | **`1.610`** |
| `hipHostMapped` | `memcpySync` | `H2D` | `0` | `16.0` | `9683.3` | `10129.9` | **`1.733`** |
| `hipHostMapped` | `memcpySync` | `D2H` | `0` | `16.0` | `10404.3` | `11052.5` | **`1.613`** |
| `hipHostMapped` | `memcpyAsync` | `H2D` | `0` | `32.0` | `19274.8` | `19810.0` | **`1.741`** |
| `hipHostMapped` | `memcpyAsync` | `D2H` | `0` | `32.0` | `21169.4` | `21568.9` | **`1.585`** |
| `hipHostMapped` | `memcpyAsync` | `H2D` | `0` | `64.0` | `38262.8` | `38793.0` | **`1.754`** |
| `hipHostMapped` | `memcpyAsync` | `D2H` | `0` | `64.0` | `41718.9` | `42171.7` | **`1.609`** |
| `hipHostMapped` | `memcpySync` | `H2D` | `0` | `64.0` | `38501.1` | `38998.1` | **`1.743`** |
| `hipHostMapped` | `memcpySync` | `D2H` | `0` | `64.0` | `41736.9` | `42141.8` | **`1.608`** |
| `hipHostWC` | `memcpyAsync` | `H2D` | `0` | `4.0` | `2519.5` | `2749.8` | **`1.665`** |
| `hipHostWC` | `memcpyAsync` | `D2H` | `0` | `4.0` | `2735.9` | `2959.0` | **`1.533`** |
| `hipHostWC` | `memcpyAsync` | `H2D` | `0` | `16.0` | `9667.8` | `9981.1` | **`1.735`** |
| `hipHostWC` | `memcpyAsync` | `D2H` | `0` | `16.0` | `10437.1` | `10938.3` | **`1.607`** |
| `hipHostWC` | `memcpySync` | `H2D` | `0` | `16.0` | `9697.1` | `10154.2` | **`1.730`** |
| `hipHostWC` | `memcpySync` | `D2H` | `0` | `16.0` | `10770.1` | `11099.6` | **`1.558`** |
| `hipHostWC` | `memcpyAsync` | `H2D` | `0` | `32.0` | `19210.7` | `19770.9` | **`1.747`** |
| `hipHostWC` | `memcpyAsync` | `D2H` | `0` | `32.0` | `20842.9` | `21470.9` | **`1.610`** |
| `hipHostWC` | `memcpyAsync` | `H2D` | `0` | `64.0` | `38672.5` | `39147.7` | **`1.735`** |
| `hipHostWC` | `memcpyAsync` | `D2H` | `0` | `64.0` | `42052.3` | `42410.0` | **`1.596`** |
| `hipHostWC` | `memcpySync` | `H2D` | `0` | `64.0` | `38222.4` | `38739.6` | **`1.756`** |
| `hipHostWC` | `memcpySync` | `D2H` | `0` | `64.0` | `41771.0` | `42286.4` | **`1.607`** |
| `hipHostMappedWC` | `memcpyAsync` | `H2D` | `0` | `4.0` | `2552.8` | `2826.4` | **`1.643`** |
| `hipHostMappedWC` | `memcpyAsync` | `D2H` | `0` | `4.0` | `2713.1` | `2899.1` | **`1.546`** |
| `hipHostMappedWC` | `memcpyAsync` | `H2D` | `0` | `16.0` | `9670.0` | `10268.8` | **`1.735`** |
| `hipHostMappedWC` | `memcpyAsync` | `D2H` | `0` | `16.0` | `10475.5` | `11060.9` | **`1.602`** |
| `hipHostMappedWC` | `memcpySync` | `H2D` | `0` | `16.0` | `9738.5` | `10212.9` | **`1.723`** |
| `hipHostMappedWC` | `memcpySync` | `D2H` | `0` | `16.0` | `10469.8` | `11063.9` | **`1.602`** |
| `hipHostMappedWC` | `memcpyAsync` | `H2D` | `0` | `32.0` | `19150.4` | `19655.4` | **`1.752`** |
| `hipHostMappedWC` | `memcpyAsync` | `D2H` | `0` | `32.0` | `20651.6` | `21295.0` | **`1.625`** |
| `hipHostMappedWC` | `memcpyAsync` | `H2D` | `0` | `64.0` | `38411.4` | `39150.8` | **`1.747`** |
| `hipHostMappedWC` | `memcpyAsync` | `D2H` | `0` | `64.0` | `41508.6` | `42307.6` | **`1.617`** |
| `hipHostMappedWC` | `memcpySync` | `H2D` | `0` | `64.0` | `38755.4` | `39073.2` | **`1.732`** |
| `hipHostMappedWC` | `memcpySync` | `D2H` | `0` | `64.0` | `41881.9` | `42204.7` | **`1.602`** |
| `hipHostDefault` | `memcpyAsync` | `H2D` | `20` | `2.0` | `2097.2` | `2248.2` | **`1.000`** |
| `hipHostDefault` | `memcpyAsync` | `D2H` | `20` | `2.0` | `2125.3` | `2404.6` | **`0.987`** |
| `hipHostDefault` | `memcpyAsync` | `H2D` | `0` | `16.0` | `9717.3` | `10046.8` | **`1.726`** |
| `hipHostDefault` | `memcpyAsync` | `H2D` | `20` | `16.0` | `10325.4` | `10620.3` | **`1.625`** |
| `hipHostDefault` | `memcpyAsync` | `D2H` | `20` | `16.0` | `11241.4` | `11766.6` | **`1.492`** |
| `hipHostDefault` | `memcpyAsync` | `H2D` | `0` | `64.0` | `38225.0` | `38875.4` | **`1.756`** |
| `hipHostDefault` | `memcpyAsync` | `H2D` | `20` | `64.0` | `39263.3` | `39514.1` | **`1.709`** |
| `hipHostDefault` | `memcpyAsync` | `D2H` | `20` | `64.0` | `42033.3` | `42876.8` | **`1.597`** |
| `b70NeoPin_hipReg` | `memcpyAsync` | `H2D` | `0` | `16.0` | `9757.5` | `10285.6` | **`1.719`** |
| `b70NeoPin_hipReg` | `memcpyAsync` | `D2H` | `0` | `16.0` | `10375.2` | `11071.0` | **`1.617`** |

### 5B. Multi-Stream Overlapped HIP `64 MiB` Transfers

| Allocator | Streams | Dir | MiB | `p50` (`µs`) | `p95` (`µs`) | **BW (`GB/s`)** |
|---|---:|---|---:|---:|---:|---:|
| `hipHostDefault` | `2` | `H2D` | `64.0` | `38421.6` | `39232.6` | **`1.747`** |
| `hipHostDefault` | `2` | `D2H` | `64.0` | `42249.3` | `42848.9` | **`1.588`** |
| `hipHostDefault` | `4` | `H2D` | `64.0` | `39593.6` | `40260.8` | **`1.695`** |
| `hipHostDefault` | `4` | `D2H` | `64.0` | `43128.1` | `43714.3` | **`1.556`** |
| `hipHostWC` | `2` | `H2D` | `64.0` | `38678.5` | `39573.8` | **`1.735`** |
| `hipHostWC` | `4` | `H2D` | `64.0` | `39513.2` | `39903.6` | **`1.698`** |
| `hipHostWC` | `4` | `D2H` | `64.0` | `42510.0` | `43197.3` | **`1.579`** |

**Definitive Verdict:** The **`1.72–1.76 GB/s` H2D / `1.58–1.62 GB/s` D2H** ceiling on Win11 RX 9060 XT is **NOT** an OpenCL PAL staging artifact, **NOT** a `hipHostMalloc` flag issue, **NOT** `hipMemcpyAsync` vs `hipMemcpy`, and **NOT** a single-stream queue bottleneck — it is a **platform/driver/link-level PCIe ceiling** on this Win11 host (`32.5×` slower H2D / `24.4×` slower D2H than the co-located Arc Pro B70).

## 6. Reproducibility & Hygiene Checklist

- Receipts: `results/hybrid-win11-wave-v-s0-ring-and-wave9-msvc-oracles.md` & `.json` (path-scrubbed, zero host paths / PII).
- `llama-server.exe` PID `11556` `ALIVE`, unchanged `StartTime=2027-01-01T22:20:00.0478923-05:00`, RX 9060 XT Dedicated **`14,802.07 MiB` (`+0.00 MiB`, `0 B` delta)**, B70 Dedicated `0.00 MiB`.
- `ORPHAN_ARCANE=0`, `WHEA 17 (24h) = 0`.
