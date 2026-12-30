# Wave-75M3A — MiniCPM-o 5.5 Stage 3A Zero-New-Kernel Harvest (`1× B70`, `0-ULP` Lossless)

- **models:** opus=W75M3A kimi=W75M3A astra=W75M3A carbon=W75M3A
- **playbook:** no-change(MiniCPM-o 5.5 Stage 3A zero-new-kernel harvest: GDN SLM prefill, stacked GDN projection, XMX P-buffer reuse, Balanced/Speed chunk=512; planar `lm_head` defaulted off)
- **Date (UTC):** 2026-12-30
- **Hardware:** `steve-TURIND8-2L2T`, Card 4 (`0000:a3:00.0`, `ONEAPI_DEVICE_SELECTOR=level_zero:4`, `ZE_ENABLE_PCI_ID_DEVICE_ORDER=1`, `ZES_ENABLE_SYSMAN=1`, `--card 0`), `15 GiB` RAM, staged `NEO 26.44` (`ocloc 26.44.40734.8`, `IGC 2.43.9`)
- **Model:** `/mnt/fast-ai/llm-models/MiniCPM-o-5_5-gguf/MiniCPM-o-5_5-Q4_K_M.gguf` (`arch=qwen35moe`, MoE `256×8`, `L=40`, `E=2048`, `FF=512`, `H=16/2`, `HD=256`, `V=248168`)
- **Binary SHA-256:** `93ceaefe396cdfd7c7aea8d4ac597c210156884c0ef01579e3e0471a00758368` (baseline `ac371d196f76bab003fe5294b7aa8fcbdea11bb411ed0ccf0cfa885d269adf46`)
- **`.ze_info` gate:** `images=71`, `kernels=6423`, `spills=6 (+0)`, `private_kernels=19 (+0)`, `thread_buffer_kernels=31 (+0)`, `new_or_changed=[]`
- **Host tests & audits:** `env-check --no-allowlist 66/0/0/0/0`, unittests `29/29 OK`; Carbon Pro (`1f66018b-b7f0-4135-a7ad-7f1fd97c6b77`) `PASS (0/0/5)`; Codex Astra 6.3 `xhigh` (`task-136036`) `FAIL (0/2/4)` → all P1/P2s fixed (`B70_QWEN35_PLANAR_LM_HEAD=0` default, Lossless `max_prefill_chunk()` capped at `256`, `upload_gdn_stack` `ti->file_ptr`, `tp==1` guards).
- **Fault gate:** `systemd-run --user --scope -p MemoryHigh=12G`, `TOTAL_NEW_GPU_FAULTS=0`.

## Scope (3 Code/Test Files, Zero Kernel/Header/Off-Limits Edits)
- `arcane/src/models/qwen35_graph.hpp`:
  1. `B70_QWEN35_GDN_SLM_PREFILL` (default `1`, `=0` rollback, `tp==1`, `slm_plan.esimd_gdn=false`, `S==128 && M>=16`)
  2. `B70_QWEN35_STACK_GDN_PROJ` (default `1`, `=0` rollback, `tp==1`, `ti->file_ptr` per slice, `QkvZAlphaBeta` & `ZAlphaBeta` at `M==1`)
  3. `B70_QWEN35_PLANAR_LM_HEAD` (default **`0` opt-in** per Astra P1-1 — non-0-ULP & bimodal decode speed)
  4. `B70_QWEN35_REUSE_XMX_SPLIT` (default `1`, `=0` rollback, `tp==1`, `Q4->Q4/Q6` OK, `Q6->Q4` rejected) + `B70_QWEN35_PREFILL_CHUNK` (default `512` for Balanced/Speed MoE without drafter; **`max_prefill_chunk()` capped at `256` in Lossless** per Astra P1-2)
- `arcane/tests/test_minicpmo55_stage2_cpu.py` (minimal fixture sync)
- `arcane/tests/test_minicpmo55_stage3a_cpu.py` (new extracted-helper host tests)

## Phase 2 — Headline Paired Fresh-Process ABBA (`OFF→ON→ON→OFF`, 2 Procs/Arm, `B70_PROF=0`, `--kv f16`, `no_prefix_reuse=True`)

### Lossless (`0-ULP` bit-exact, `tok_sha` 100% match; vs. `llama.cpp-omni` `80.44 tok/s`)

| Workload | `OFF` Mean | `ON` Mean | Δ% | Paired Δ min/max | Paired `ms` Δ% |
|---|---:|---:|---:|---:|---:|
| `code_nothink` (`125` tok) | `137.68` | **`141.34`** | **`+2.66%`** | `[+3.62, +3.71]` | `-2.59%` |
| `math_nothink` (`96` tok) | `126.50` | **`129.62`** | **`+2.47%`** | `[+3.02, +3.23]` | `-2.40%` |
| `prose_nothink` (`56` tok) | `132.11` | **`135.70`** | **`+2.73%`** | `[+3.32, +3.88]` | `-2.64%` |
| **Decode Mean** | `132.10` | **`135.55`** | **`+2.62%`** | — | **`+68.5%` vs oracle** |
| `P512` | `1,496.60` | **`1,825.40`** | **`+21.97%`** | `[+316.90, +340.70]` | `-18.01%` |
| `P2048` | `1,842.65` | **`2,393.20`** | **`+29.88%`** | `[+547.60, +553.50]` | `-23.01%` |
| `P8192` | `1,865.10` | **`2,447.65`** | **`+31.23%`** | `[+580.50, +584.60]` | `-23.80%` |

*(Source: `task-136159.log`; harness hit a `KeyError: 'P512'` inside the summary table formatter after all 6 workloads completed cleanly with `TOTAL_NEW_GPU_FAULTS=0`.)*

### Balanced (`tok_sha` 100% match; vs. `llama.cpp-omni` `80.44 tok/s`)

| Workload | `OFF` Mean | `ON` Mean | Δ% | Paired Δ min/max | Paired `ms` Δ% |
|---|---:|---:|---:|---:|---:|
| `code_nothink` (`125` tok) | `137.33` | **`141.32`** | **`+2.91%`** | `[+3.30, +4.69]` | `-2.83%` |
| `math_nothink` (`96` tok) | `132.89` | **`136.38`** | **`+2.63%`** | `[+3.41, +3.57]` | `-2.56%` |
| `prose_nothink` (`56` tok) | `132.52` | **`136.05`** | **`+2.66%`** | `[+3.49, +3.56]` | `-2.59%` |
| **Decode Mean** | `134.25` | **`137.92`** | **`+2.73%`** | — | **`+71.5%` vs oracle** |
| `P512` | `1,859.30` | **`2,101.75`** | **`+13.04%`** | `[+241.10, +243.80]` | `-11.54%` |
| `P2048` | `2,449.60` | **`2,880.65`** | **`+17.60%`** | `[+428.00, +434.10]` | `-14.97%` |
| `P8192` | `2,510.10` | **`2,949.45`** | **`+17.50%`** | `[+439.20, +439.50]` | `-14.90%` |

## Phase 1 — 7-Arm Single-Lever Ablation (`B70_PROF=0`, `--kv f16`)

### Lossless

| Arm | Dec Mean | Code / Math / Prose | `P512` (ms) | `P2048` (ms) | `P8192` (ms) | VRAM (GiB) | RSS (KiB) |
|---|---:|---|---:|---:|---:|---:|---:|
| `ALL_OFF` | `132.65` | `137.81 / 127.17 / 132.97` | `1,517.3` (337.4) | `1,844.8` (1,110.2) | `1,885.9` (4,343.8) | `19.98` | `334,828` |
| `+GDN_SLM` | `132.12` | `137.66 / 126.40 / 132.30` | **`1,851.5`** (276.5) | **`2,393.0`** (855.8) | **`2,446.8`** (3,348.0) | `19.98` | `334,776` |
| `+STACK_GDN` | **`135.81`** | `141.81 / 129.72 / 135.91` | `1,508.9` (339.3) | `1,844.6` (1,110.3) | `1,877.1` (4,364.2) | `19.98` | `334,184` |
| `+PLANAR_HEAD` *(default 0)* | `132.04` | `134.68 / 135.07 / 126.37` | `1,487.4` (344.2) | `1,837.6` (1,114.5) | `1,870.8` (4,378.9) | `19.98` | `490,176` |
| `+REUSE_P` | `131.76` | `137.42 / 125.29 / 132.56` | `1,496.1` (342.2) | `1,847.0` (1,108.8) | `1,869.8` (4,381.1) | `19.98` | `334,864` |
| `+CHUNK_512` *(capped 256)* | `132.04` | `137.37 / 126.24 / 132.52` | `1,490.8` (343.4) | `1,840.2` (1,112.9) | `1,867.3` (4,387.1) | `20.04` | `334,736` |
| `ALL_ON` | **`136.01`** | `141.64 / 130.31 / 136.08` | **`1,836.9`** (278.7) | **`2,399.0`** (853.7) | **`2,449.9`** (3,343.8) | `20.04` | `334,616` |

### Balanced

| Arm | Dec Mean | Code / Math / Prose | `P512` (ms) | `P2048` (ms) | `P8192` (ms) | VRAM (GiB) | RSS (KiB) |
|---|---:|---|---:|---:|---:|---:|---:|
| `ALL_OFF` | `133.90` | `137.89 / 132.12 / 131.68` | `1,853.6` (276.2) | `2,429.8` (842.9) | `2,511.6` (3,261.6) | `19.98` | `335,404` |
| `+GDN_SLM` | `133.75` | `137.37 / 132.08 / 131.81` | `1,854.5` (276.1) | `2,427.6` (843.6) | `2,511.8` (3,261.4) | `19.98` | `335,364` |
| `+STACK_GDN` | **`137.53`** | `141.33 / 135.69 / 135.58` | `1,843.4` (277.8) | `2,444.2` (837.9) | `2,513.8` (3,258.8) | `19.98` | `334,952` |
| `+PLANAR_HEAD` *(default 0)* | `135.46` | `135.12 / 143.42 / 127.85` | `1,854.8` (276.0) | `2,442.8` (838.4) | `2,514.4` (3,258.1) | `19.98` | `491,808` |
| `+REUSE_P` | `134.53` | `137.83 / 133.08 / 132.67` | `1,839.6` (278.3) | `2,436.2` (840.6) | `2,515.5` (3,256.6) | `19.98` | `334,780` |
| `+CHUNK_512` | `133.36` | `136.92 / 131.78 / 131.39` | **`2,109.6`** (242.7) | **`2,865.3`** (714.8) | **`2,939.8`** (2,786.6) | `20.04` | `334,396` |
| `ALL_ON` | **`137.29`** | `141.10 / 135.61 / 135.16` | **`2,095.7`** (244.3) | **`2,874.4`** (712.5) | **`2,950.1`** (2,776.9) | `20.04` | `334,436` |

## Phase 3 — `0-ULP` Parity, Oracle Parity, Determinism & Admission (`ALL_ON`, `TOTAL_NEW_GPU_FAULTS=0`)

- **Phase 3A (`0-ULP` vs `ALL_OFF`, Lossless `kv=f16`):**
  - `+GDN_SLM`, `+STACK_GDN`, `+REUSE_P` (`P2048`, `code_nothink`, `math_nothink`) and `+CHUNK_512` (`P2048`): **`exact_0_ulp`** (`tokens_exact=True`, `cos=1.0`, `max_abs=0.0`).
  - `+PLANAR_HEAD` (kept default **`0`**): `bounded_delta` (`tokens_exact=True`, `h_0ulp=True`, `max_abs=3.3–4.8e-6`, `+156 MiB` host RSS, bimodal decode).
- **Phase 3B (Oracle vs `llama.cpp-omni` `0f7114f0`):**
  - `6/6` single-turn cases **`pass=True`**, `top1=True`, logit cos `0.999815–0.999986` (`64/64` exact on 4/6 cases).
  - `multiturn_t2`: `top1=True` (`7525`), `recall_84=True`, `recall_Ottawa=True`, **bit-for-bit identical to Wave-75M2** (`dumped_logits_sha256=3c525c70…`, `dumped_hidden_sha256=f3e461e7…`; `pass=False` in harness only reflects strict `hidden_cosine >= 0.999` vs `0.998947`, unchanged from W75M2).
- **Phase 3C (2-Proc Determinism):** **`3/3 pass=True`** (`code_nothink`, `math_think`, `prose_nothink`).
- **Phase 3D (VRAM Admission, `ALL_ON`, `kv=f16`):** `8K = 20.04 GiB`, `32K = 20.51 GiB`, **`131K = 22.38 GiB`** (`+0.06 GiB` vs W75M2, `0.47 GiB` RSS, `0` swap delta, `0` faults).

## Phase 3E — Post-W75M3A `B70_PROF=1` Profile (`ALL_ON`, Key Findings for Wave-75M3B)

- **Decode (`math_nothink`, `steps=63`, `launches/step = 342.0` down from `372.0`):**
  - Lossless: `wall=10.239`, `gpu_busy=9.253 ms/step`; Balanced: `wall=9.677`, `gpu_busy=8.699 ms/step`.
  - `gdn_qkv_z` (now absorbs `gdn_alpha_beta`): `2.209 ms` (Lossless) / `2.193 ms` (Balanced) — down `-0.250 / -0.267 ms/step` from `2.459 / 2.460 ms` combined in W75M2!
  - `moe_gu_down`: `1.558 ms` (Lossless) / `1.556 ms` (Balanced).
  - **`moe_router` decode gap confirmed real (NOT a one-time stall!):** Lossless **`1.053 ms/step`** (`26.31 us/call`) vs. Balanced **`0.539 ms/step`** (`13.48 us/call`) — exact match to W75M2 (`1.035` vs `0.538 ms/step`), a repeatable **`0.514 ms/step` (`~7%`) Lossless decode gap**!
  - `attn`: `1.213 / 1.205 ms`, `lm_head`: `1.137 / 1.132 ms`, `gdn_core`: `0.485 / 0.479 ms`, `gdn_out`: `0.432 / 0.428 ms`, `shexp`: `0.879 / 0.880 ms`.
- **Prefill (`P2048`, `launches/step = 401.1` / `401.2`):**
  - Lossless (`steps=8`, `M=256`, `868.4 ms` total): `moe_gu_down 344.0 ms` (`39.6%`), `gdn_qkv_z 146.5 ms` (`16.9%`), `attn 93.5 ms` (`10.8%`), `gdn_core 73.6 ms` (`8.5%`), `gdn_out 47.8 ms` (`5.5%`), `gdn_alpha_beta 38.3 ms` (`4.4%`).
  - Balanced (`steps=4`, `M=512`, `715.6 ms` total): `moe_gu_down 266.0 ms` (`37.2%`), `gdn_qkv_z 145.3 ms` (`20.3%`), `gdn_core 84.0 ms` (`11.7%`), `attn 83.0 ms` (`11.6%`), `gdn_out 46.7 ms` (`6.5%`), `gdn_alpha_beta 20.8 ms` (`2.9%`), `moe_router 23.2 ms` (`3.2%`).

Next: **Wave-75M3B** — raw-layout `128-GRF` dense prefill team kernel (`qwen35_dense_prefill_fast.hpp`), `moe_router` Lossless `0.514 ms/step` gap fix, `gdn_qkv_z`/FullAttn/`shexp` decode fusions, and `32`-row MoE prefill tiles.
