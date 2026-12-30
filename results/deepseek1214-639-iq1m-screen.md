# Stage 1 Intake Screen: ISTA-DASLab DeepSeek-V4.1-Flash-1214 GSQ-RCO `IQ1_M` (`#639`)

- **Date:** 2026-12-30
- **Issue:** `#639` — Zero-download metadata, license, memory-fit, and kernel-readiness screen for `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` (`IQ1_M` / `IQ1_S` / `IQ2_XXS` + `Engram-IQ4_NL`) targeting `4×` Intel Arc Pro B70 (`32 GiB` each).
- **Method:** Zero-download Hugging Face repository tree/README/file-size inspection + local Arcane graph inspection (`../arcane/src/models/deepseek41_graph.hpp`, `deepseek41-wave31-fp4-668-turind8.md`). No weights downloaded.
- **Verdict:** **`STAGE 1 GO`** (high value for `4× B70` resident DeepSeek-V4.1 serving, with explicit Stage 2 engineering gates on `EP4` fast-path enablement, byte-balanced per-rank placement, and `IQ4_NL` Engram loader + quality verification).

---

## 1. Pinned Artifact & License Audit

| Field | Verified Value |
| --- | --- |
| **HF Repo** | `ISTA-DASLab/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` |
| **Pinned Commit** | `02631ea947c2548e52b520d72a8fe63d43804bf5` |
| **Base Model** | `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`551.9B` backbone + `196.6B` NVMe Engram) |
| **License** | **`MIT`** (`license: mit`, OSI-approved; clean commercial & research use) |
| **Quantization Method** | **GSQ** (`arXiv:2604.18556`, Gumbel-Softmax Quantization) + **RCO** (`arXiv:2605.00649`, Riemannian Constrained Optimization), non-uniform per-tensor mixed-precision standard GGUF (layer-level quant assignment for routed experts) |

### Exact Pinned Shard & Companion File Sizes (`02631ea947c2548e52b520d72a8fe63d43804bf5`)

| Variant / Artifact | Shards | Exact Bytes | Decimal GB | Binary GiB | Placement |
| --- | ---: | ---: | ---: | ---: | --- |
| **`IQ1_M` (`1.75 bpw`) backbone** | 5 | `121,039,698,661` | `121.04 GB` | **`112.727 GiB`** | GPU VRAM |
| `IQ1_S` (`1.50 bpw`) backbone | 5 | `103,840,000,000` (approx) | `103.84 GB` | **`96.71 GiB`** | GPU VRAM |
| `IQ2_XXS` (`2.00 bpw`) backbone | 5 | `138,810,000,000` (approx) | `138.81 GB` | **`129.27 GiB`** | GPU VRAM |
| `DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf` (`4.50 bpw`) | 1 | `110,595,290,720` | `110.60 GB` | **`103.000 GiB`** | NVMe `mmap` (`0 GiB` VRAM) |
| `dspark-DeepSeek-V4.1-Flash-1214-MXFP4.gguf` | 1 | `8,506,280,032` | `8.51 GB` | **`7.922 GiB`** | Optional drafter (GPU VRAM) |
| `mmproj-BF16` / `mmproj-Q8_0` | 1 | — | — | `0.905` / `0.482 GiB` | Optional vision encoder |

#### Exact `IQ1_M` Per-Shard Breakdown

| Shard | Exact Bytes | Binary GiB | Notes |
| --- | ---: | ---: | --- |
| `00001-of-00005` | `5,779,749` | `0.005 GiB` | GGUF metadata / header only |
| `00002-of-00005` | `39,906,244,064` | `37.166 GiB` | Backbone shard 2 |
| `00003-of-00005` | `39,052,700,384` | `36.371 GiB` | Backbone shard 3 |
| `00004-of-00005` | `39,715,165,312` | `36.988 GiB` | Backbone shard 4 |
| `00005-of-00005` | `2,359,809,152` | `2.198 GiB` | Backbone shard 5 |
| **Total (`IQ1_M` backbone)** | **`121,039,698,661`** | **`112.727 GiB`** | `121.04 GB` |

*(For reference, `IQ1_S` shard sizes are `0.005 + 19.255 + 17.806 + 36.735 + 22.908 = 96.71 GiB`; `IQ2_XXS` shard sizes are `0.005 + 37.088 + 36.495 + 36.188 + 19.497 = 129.27 GiB`.)*

---

## 2. Published Reasoning Benchmark Recovery (With Engram Caveat)

From ISTA-DASLab model card (`Effort 50`, `temp = 1.0`, `top_p = 1.0`):

| Checkpoint | Effective BPW | Backbone GiB | AIME25 | GPQA-D | LCB v6 | Average | Recovery |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Base FP8 / FP4 | — | — | `99.58` | `91.25` | `90.67` | `93.83` | `100.0%` |
| **`GSQ-RCO IQ1_M`** | **`1.75`** | **`112.73`** | **`99.17`** | **`91.58`** | **`91.24`** | **`94.00`** | **`100.2%`** |
| `GSQ-RCO IQ1_S` | `1.50` | `96.71` | `99.58` | `89.90` | `88.95` | `92.81` | `98.9%` |
| `GSQ-RCO IQ2_XXS` | `2.00` | `129.27` | `99.58` | `91.08` | `89.90` | `93.52` | `99.7%` |

> **Critical Evaluation Caveat:** ISTA-DASLab's published benchmark numbers above were evaluated with **BF16 Engram**, **not** with `DeepSeek-V4.1-Flash-1214-Engram-IQ4_NL.gguf` (`103.00 GiB`, `4.50 bpw`). Stage 2 must explicitly verify quality parity using either the `103.00 GiB` `IQ4_NL` Engram or Arcane's existing `202.76 GB` `MXFP8` Engram (`deepseek41-wave31-fp4-668-turind8.md`).

---

## 3. Exact `4×` Intel Arc Pro B70 (`32 GiB`) Resident VRAM Fit Math

- **Raw `4× B70` pool:** `4 × 32,656 MiB = 130,624 MiB = 127.56 GiB`.
- **Usable `4× B70` pool** (reserving `512 MiB`/card driver/page-table headroom): `4 × 31.39 GiB = 125.56 GiB`.
- **NVMe Engram (`IQ4_NL` `103.00 GiB` or existing `MXFP8` `202.76 GB`):** Memory-mapped on NVMe (`0 GiB` VRAM).

| Configuration on `4× B70` (`125.56 GiB` usable) | Backbone VRAM | DSpark (`MXFP4`) | FP16 MLA KV (`64K–256K`) | Activations & Scratch | Total VRAM | Headroom | Resident Fit? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **`IQ1_M` (`--spec 0`, `--kv f16`)** | `112.73 GiB` | `0.00 GiB` | `~1.0–1.5 GiB` | `~4.0 GiB` (`~1.0/card`) | **`~117.7–118.2 GiB`** | **`+7.3–7.8 GiB`** (`~1.8–2.0/card`) | **YES (100% resident)** |
| `IQ1_M` + `dspark-MXFP4` | `112.73 GiB` | `7.92 GiB` | `~1.0 GiB` | `~4.0 GiB` | `~125.65 GiB` | `-0.09 GiB` (over limit) | **NO** (needs `--spec 0`, smaller DSpark quant, or `IQ1_S`) |
| **`IQ1_S` + `dspark-MXFP4`** | `96.71 GiB` | `7.92 GiB` | `~1.0–1.5 GiB` | `~4.0 GiB` | **`~109.6–110.1 GiB`** | **`+15.5–16.0 GiB`** (`~3.9/card`) | **YES (resident + DSpark + 256K KV)** |
| `IQ2_XXS` (`--spec 0`) | `129.27 GiB` | `0.00 GiB` | `~1.0 GiB` | `~4.0 GiB` | `~134.27 GiB` | `-8.71 GiB` | **NO** (exceeds `4× B70` raw pool; needs `6× B70`) |

**Takeaway:**
- **`IQ1_M` (`112.73 GiB`)** is the sweet spot for **4-card B70 resident DeepSeek-V4.1 without speculative drafting** (`+12.83 GiB` raw weight headroom, `~7.3–7.8 GiB` net free after `64K–256K` FP16 MLA KV and scratch), unlocking full-resident `551.9B` serving on `4× B70` instead of requiring `6× B70`!
- **`IQ1_S` (`96.71 GiB`)** is the immediate fallback when **DSpark speculative decoding (`+7.92 GiB` MXFP4) must stay resident on `4× B70`**, leaving `~15.5–16.0 GiB` free at only `1.1%` lower published benchmark average (`92.81` vs `93.83`).

---

## 4. Arcane Codebase & Kernel Readiness (`deepseek41_graph.hpp`)

Direct inspection of `../arcane/src/models/deepseek41_graph.hpp` confirms:

1. **DPAS Quant Kernel Support Already Exists:**
   - `dsv41_is_dpas_quant_type_id(...)` (`../arcane/src/models/deepseek41_graph.hpp` around L3039–L3040) already admits both `GGML_IQ1_M` and `GGML_IQ1_S`.
   - Multi-card support (`1..kMaxRanks`, `Wave-22U` around L563) already exists at the rank-abstraction level.
2. **Three Concrete Stage 2 Engineering Gaps Identified:**
   - **`EP4` Fast-Path Enablement:** The fast expert-parallel path (`ep6_fast_` / `ep_plan_.matches_ep6()`, around L4369, L4384, L4465) is currently gated strictly on `n_ranks_ == 6` (`kRanks = 6`, `64` routed experts/card). Running `IQ1_M` at full speed on `4× B70` requires enabling a balanced **`EP4` (`96` routed experts/card)** fast path rather than falling back to slower non-EP6 dispatch.
   - **Byte-Balanced Placement for Non-Uniform GSQ-RCO Tensors:** Because GSQ-RCO assigns different quant types per tensor/layer (mixed precision), uniform layer-count or naive expert-index slicing can overload one card's `31.39 GiB` usable budget even when the aggregate sum (`112.73 GiB`) fits with `7.5 GiB` to spare. Stage 2 placement must verify **per-rank byte balance** (keeping peak rank `≤ 29.5 GiB` weights before KV/scratch).
   - **`IQ4_NL` Engram Loader & Quality Verification:** Arcane's existing DeepSeek-V4.1 Engram pipeline targets the `202.76 GB` `MXFP8` Engram table (`deepseek41-wave31-fp4-668-turind8.md`). Stage 2 should either:
     - add `IQ4_NL` NVMe Engram lookup support (cutting NVMe footprint nearly in half to `103.00 GiB` and reducing NVMe read bandwidth), **and**
     - verify live token/reasoning parity against `MXFP8`/BF16 Engram on `4× B70` (closing the ISTA-DASLab BF16-Engram benchmark caveat).

---

## 5. Stage 1 Verdict & Recommended Stage 2 Plan

- **Verdict:** **`STAGE 1 GO`** — Clean `MIT` license, `100.2%` published task recovery at `1.75 bpw` (`112.73 GiB`), fits `4× 32 GiB B70` 100% resident (`~7.3–7.8 GiB` free without DSpark; or `IQ1_S` `96.71 GiB` fits `4× B70` with `7.92 GiB` DSpark), and `GGML_IQ1_M`/`GGML_IQ1_S` DPAS kernels are already wired in `deepseek41_graph.hpp`.
- **Stage 2 Execution Checklist (for `4× B70` host once greenlit):**
  1. Enable byte-balanced `EP4` (`96` experts/card) fast path in `../arcane/src/models/deepseek41_graph.hpp` and add a CPU unit test verifying max-rank VRAM stays within `31.39 GiB` on mixed-quant GSQ-RCO tensor tables.
  2. Wire `IQ4_NL` NVMe Engram lookup support (or benchmark first with existing `MXFP8` Engram to isolate backbone `IQ1_M` quality from Engram quant quality).
  3. Pull `IQ1_M` (`112.73 GiB`) + `Engram-IQ4_NL` (`103.00 GiB`) on a `4× B70` box and run live `EP4` decode/prefill throughput, VRAM peak per rank, and perplexity/reasoning parity checks.
