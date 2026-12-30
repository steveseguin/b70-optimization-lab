# Wave-75M2 — MiniCPM-o 5.5 Stage 2 Thinker Bring-Up on 1× Intel Arc Pro B70

- **models:** opus=W75M2 kimi=W75M2 astra=W75M2 carbon=W75M2
- **playbook:** no-change(MiniCPM-o 5.5 Stage 2 Thinker tap, `output.weight` validation, fine-grained `B70_PROF` GDN/MoE spans, and Card-4 baseline gate)
- **Date (UTC):** 2026-12-30
- **Hardware:** `steve-TURIND8-2L2T`, Card 4 (`0000:a3:00.0`, `ONEAPI_DEVICE_SELECTOR=level_zero:4`, `ZE_ENABLE_PCI_ID_DEVICE_ORDER=1`, `ZES_ENABLE_SYSMAN=1`, `--card 0`), `15 GiB` RAM, staged `NEO 26.44` (`ocloc 26.44.40734.8`, `IGC 2.43.9`)
- **Model:** `/mnt/fast-ai/llm-models/MiniCPM-o-5_5-gguf/MiniCPM-o-5_5-Q4_K_M.gguf` (`arch=qwen35moe`, MoE `256×8`, `L=40`, `E=2048`, `FF=512`, `H=16/2`, `HD=256`, `V=248168`)
- **Binary SHA-256:** `ac371d196f76bab003fe5294b7aa8fcbdea11bb411ed0ccf0cfa885d269adf46` (baseline `524c2e499798b5373b1a20f8983e587e287488e3303fe409f3e81ebda423676c`)
- **`.ze_info` gate:** `images=71`, `kernels=6423`, `spills=6 (+0)`, `private_kernels=19 (+0)`, `thread_buffer_kernels=31 (+0)`, `new_or_changed=[]`
- **Host tests & audits:** `env-check --no-allowlist` `66/0/0/0/0`, CPU unit tests `24/24 OK`, gate `--self-test` `PASS`; Astra 6.3 `xhigh` `FAIL (0/2/4)` → all P1/P2s fixed; Carbon Pro `PASS (0/0/9)` → P2s folded.
- **Fault gate:** `systemd-run --user --scope -p MemoryHigh=12G`, `aborted=false`, `TOTAL_NEW_GPU_FAULTS=0`.

## Scope (4 Files, Disjoint TUs)
- `arcane/src/models/qwen35_tap.hpp` (new, 29-line host-only `Qwen35TapInterface`)
- `arcane/src/models/qwen35_graph.hpp` (`output.weight` shape validation with `cfg > 0` `uint64_t` comparison, `Qwen35TapInterface` with pre-`run_trunk` `hidden_sink_->reserve()`, preflight `wait_and_throw()` across all participating queues in `copy_last_logits()`, `fill_hidden_sink()` drain+clear on throw, 13 fine-grained `B70_PROF=1` GDN/MoE spans)
- `arcane/tools/b70_engine.cpp` (`--dump-logits` / `--dump-hidden`, canonical+equivalent alias and `--model` self-overwrite rejection, buffered copy before file write)
- `arcane/tests/test_minicpmo55_stage2_cpu.py` (new host-only C++20/Python tests)

Only `qwen35_tu.o` and `b70_engine_main.o` were recompiled; `model_graph.hpp`, `arcane/include/kernels/**`, `steve-b70s`, and Windows paths are untouched.

## Section 1 — Oracle Parity vs. `OpenBMB/llama.cpp-omni` (`0f7114f0`, Card 4, `--kv f16`)

| Case | Prompt Len | Top-1 Match | Top-5 Overlap | Logit Cosine | Logit MaxAbs | Hidden Cosine | Hidden MaxAbs | Exact Prefix / Match | Parity |
|---|---:|:---:|:---:|---:|---:|---:|---:|---:|:---:|
| `code_nothink` | 31 | True | 5/5 | 0.999900 | 0.129483 | 0.999886 | 0.148487 | 64 / 64/64 | `parity_ok=True` |
| `math_nothink` | 35 | True | 5/5 | 0.999986 | 0.075149 | 0.999975 | 0.066333 | 23 / 24/64 | `parity_ok=True` |
| `prose_nothink` | 24 | True | 5/5 | 0.999970 | 0.087486 | 0.999972 | 0.088774 | 56 / 56/64 | `parity_ok=True` |
| `code_think` | 23 | True | 5/5 | 0.999954 | 0.094425 | 0.999955 | 0.097725 | 64 / 64/64 | `parity_ok=True` |
| `math_think` | 28 | True | 5/5 | 0.999815 | 0.168455 | 0.999866 | 0.166016 | 64 / 64/64 | `parity_ok=True` |
| `prose_think` | 22 | True | 5/5 | 0.999831 | 0.148333 | 0.999862 | 0.149260 | 64 / 64/64 | `parity_ok=True` |
| `multiturn_t2` | 94 | True | 4/5 | 0.999170 | 0.991938 | 0.998947 | 0.364426 | 21 / 21/48 | `recall_84=True, recall_Ottawa=True` |

- `multiturn_t2` decoded text: `'Your favorite number multiplied by 2 is 84, and the city you mentioned is Ottawa.<|im_end|>'`
- Tokenizer raw `E` parity: **`6/6` exact** (`TC` skipped because `qwen35moe` has no native template path yet).

## Section 2 — `0-ULP` Determinism (2 Fresh Processes, Lossless `--kv f16`)

| Case | Pass | Tokens Identical | Logits SHA-256 (A == B) | Hidden SHA-256 (A == B) |
|---|:---:|:---:|---|---|
| `code_nothink` | True | True | `b5903086775b…` | `c0cb9fc5cb79…` |
| `math_think` | True | True | `09d8bc741acd…` | `047167819ef9…` |
| `prose_nothink` | True | True | `50f6d8fdf6ec…` | `69f863c5bbd4…` |

`all_deterministic=True` (`3/3` bit-identical tokens, logits, and hidden states).

## Section 3 — VRAM Admission, Peak Host RSS & Swap Delta (`1× B70`, `--kv f16`)

| Context | Pass / OOM | VRAM (GiB) | Free on 32 GiB B70 | Max RSS (KiB / MiB) | Swap Delta |
|---:|:---:|---:|---:|---:|---:|
| `8192` | PASS / False | `19.98` | `~12.0 GiB` | `495,084` (`483.5 MiB`) | `0` |
| `32768` | PASS / False | `20.45` | `~11.6 GiB` | `495,052` (`483.4 MiB`) | `0` |
| `131072` | PASS / False | `22.32` | `~9.7 GiB` | `494,888` (`483.3 MiB`) | `0` |

Stage 4 omni towers (`vision 1.03 + audio 0.59 + tts/proj 0.78 + token2wav 0.86 = 3.26 GiB`) fit comfortably with **`~6.4 GiB`** headroom even at `ctx=131072`.

## Section 4 — Clean `B70_PROF=0` Baselines (`--kv f16`, `no_prefix_reuse=True`)

### Decode (`gen=128` cap; vs. `llama.cpp-omni` `80.44 tok/s`)

| Mode | `code_nothink` | `math_nothink` | `prose_nothink` | Mean (tok/s) | vs. `llama.cpp-omni` |
|---|---:|---:|---:|---:|---:|
| **Lossless** | `137.60` (125 tok) | `125.49` (96 tok) | `132.18` (56 tok) | **`131.76`** | **`+63.8%`** |
| **Balanced** | `137.72` (125 tok) | `133.17` (96 tok) | `132.55` (56 tok) | **`134.48`** | **`+67.2%`** |

*(Cold `gen=16` runs in Section 3 reported `76.1–76.9 tok/s` due to startup ramp.)*

### Prefill (Synthetic IDs, Fresh Process per Length, `no_prefix_reuse=True`)

| Mode | `P512` (tok/s) | `P2048` (tok/s) | `P8192` (tok/s) |
|---|---:|---:|---:|
| **Lossless** | `1,477.8` (`346.47 ms`) | `1,846.5` (`1,109.14 ms`) | `1,871.9` (`4,376.27 ms`) |
| **Balanced** | `1,870.1` (`273.78 ms`) | `2,462.3` (`831.76 ms`) | `2,515.9` (`3,256.14 ms`) |

## Section 4 — `B70_PROF=1` Fine-Grained Breakdown (`372` launches/step decode, `401.1` prefill)

### Decode (`math_nothink`, `gen=64`, `steps=63`)

| Bucket | Lossless ms/step (%wall) | Balanced ms/step (%wall) | Calls/step | Category |
|---|---:|---:|---:|---|
| `gdn_qkv_z` | `2.152` (20.40%) | `2.154` (21.44%) | 30 | GDN |
| `moe_gu_down` | `1.565` (14.83%) | `1.557` (15.49%) | 40 | MoE/FFN |
| `attn` | `1.217` (11.53%) | `1.213` (12.07%) | 10 | FullAttn |
| `lm_head` | `1.126` (10.67%) | `1.126` (11.21%) | 1 | lm_head |
| `moe_router` | `1.035` (9.81%) | `0.538` (5.36%) | 40 | MoE/FFN |
| `gdn_core` | `0.479` (4.54%) | `0.483` (4.81%) | 30 | GDN |
| `gdn_out` | `0.435` (4.12%) | `0.439` (4.37%) | 30 | GDN |
| `moe_shexp_gu` | `0.373` (3.54%) | `0.370` (3.69%) | 40 | MoE/FFN |
| `gdn_alpha_beta` | `0.307` (2.91%) | `0.306` (3.05%) | 30 | GDN |
| `moe_shexp_down` | `0.305` (2.89%) | `0.302` (3.01%) | 40 | MoE/FFN |
| `moe_route` | `0.261` (2.47%) | `0.262` (2.61%) | 40 | MoE/FFN |
| `moe_shexp_gate` | `0.208` (1.97%) | `0.207` (2.06%) | 40 | MoE/FFN |
| `embed` | `0.024` (0.22%) | `0.024` (0.24%) | 1 | embed |
| **Total wall / gpu_busy** | **`10.549` / `9.484 ms`** | **`10.049` / `8.983 ms`** | **372.0** | — |

Category rollups (decode): Lossless `MoE/FFN 3.747 (35.51%)`, `GDN 3.373 (31.97%)`, `FullAttn 1.217 (11.53%)`, `lm_head 1.126 (10.67%)`, `embed 0.024 (0.22%)`; Balanced `GDN 3.382 (33.67%)`, `MoE/FFN 3.236 (32.22%)`, `FullAttn 1.213 (12.07%)`, `lm_head 1.126 (11.21%)`, `embed 0.024 (0.24%)`.

### Prefill (`P2048`, `steps=8`)

| Bucket | Lossless ms/step (%wall) | Balanced ms/step (%wall) | Calls/step | Category |
|---|---:|---:|---:|---|
| `moe_gu_down` | `43.351` (30.83%) | `43.366` (40.84%) | 40 | MoE/FFN |
| `gdn_core` | `41.218` (29.32%) | `10.319` (9.72%) | 30 | GDN |
| `gdn_qkv_z` | `18.325` (13.03%) | `18.399` (17.33%) | 30 | GDN |
| `attn` | `11.364` (8.08%) | `11.651` (10.97%) | 10 | FullAttn |
| `gdn_out` | `6.131` (4.36%) | `6.114` (5.76%) | 30 | GDN |
| `gdn_alpha_beta` | `4.775` (3.40%) | `4.793` (4.51%) | 30 | GDN |
| `moe_route` | `4.449` (3.16%) | `0.315` (0.30%) | 40 | MoE/FFN |
| `moe_shexp_gu` | `4.067` (2.89%) | `4.038` (3.80%) | 40 | MoE/FFN |
| `moe_router` | `2.991` (2.13%) | `3.236` (3.05%) | 40 | MoE/FFN |
| `moe_shexp_down` | `1.257` (0.89%) | `1.258` (1.18%) | 40 | MoE/FFN |
| `gdn_norm` | `0.667` (0.47%) | `0.647` (0.61%) | 30 | GDN |
| `moe_shexp_gate` | `0.441` (0.31%) | `0.439` (0.41%) | 40 | MoE/FFN |
| `embed` | `0.156` (0.11%) | `0.211` (0.20%) | 1 | embed |
| `lm_head` | `0.149` (0.11%) | `0.148` (0.14%) | 0.1 | lm_head |
| **Total wall / gpu_busy** | **`140.603` / `139.342 ms`** | **`106.189` / `104.933 ms`** | **401.1** | — |

Category rollups (P2048 prefill): Lossless `GDN 71.116 (50.58%)`, `MoE/FFN 56.556 (40.21%)`, `FullAttn 11.364 (8.08%)`; Balanced `MoE/FFN 52.652 (49.58%)`, `GDN 40.272 (37.93%)`, `FullAttn 11.651 (10.97%)`.

## Top Stage 3 Hill-Climb Targets
1. **Unblock `MOE_KQUANT_DPAS` / `MOE_DENSE_DPAS` for `n_embd <= 2048` (`qwen35_graph.hpp:375-378`):** `moe_gu_down` is completely identical between Lossless and Balanced (`43.35` vs `43.37 ms` prefill = **`40.84%`** of Balanced P2048; `1.56 ms` decode = **`15.49%`**), explaining why Balanced decode is only `+2.1%` over Lossless!
2. **`gdn_qkv_z` (`2.15 ms = 21.4%` decode, `18.4 ms = 17.3%` Balanced prefill):** single largest decode bucket — investigate planar/fused norm+QKV+Z and `gdn_alpha_beta` fusion.
3. **`gdn_core` (`41.2 ms = 29.3%` Lossless prefill, `10.3 ms = 9.7%` Balanced prefill):** huge Lossless prefill gap vs Balanced XMX WY recurrence.
4. **Launch overhead (`372` launches/step decode; `moe_shexp_*` `120` launches + `moe_router`/`moe_route` `80` launches):** fuse shared expert and/or `gdn_alpha_beta` + `gdn_qkv_z` where ROI clears gate.
5. **Note on `B70_PROF=1` vs `B70_PROF=0` decode:** `B70_PROF=1` (`gen=64`) reports `10.05–10.55 ms/step` (`95–99.5 tok/s`) vs `B70_PROF=0` (`gen=128`) `131.8–134.5 tok/s` (`7.4–7.6 ms/step`) due to per-span profiling/event overhead across 372 launches/step; always gate Stage 3 speedups on unprofiled `B70_PROF=0` runs.
