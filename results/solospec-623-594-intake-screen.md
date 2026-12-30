# Stage 1 Intake Screen: Self-Speculative Proposal-Only LoRA (`#623` Inkling-2-Mini + `#594` NVlabs SoloSpec)

- **Date:** 2026-12-30
- **Issues:**
  - `#623`: `tarat122/inkling-selfspec-p1-draft` (`30.87M` rank-64 attention LoRA for 1-loop self-speculation on `Inkling-2-Mini`)
  - `#594`: `NVlabs/SoloSpec` + `nvidia/Qwen3.8-27B-SoloSpec` (`92.27M` rank-128 two-pass diffusion-draft LoRA + `8.28M` LiteTree head on `Qwen3.8-27B`)
- **Method:** Strictly zero-download metadata inspection (HF API, `adapter_config.json`, `manifest.json`, GitHub READMEs) + local Arcane graph inspection (`../arcane/src/models/inkling2_graph.hpp`, `../arcane/src/models/inkling2_dflash2.hpp`, `../arcane/src/models/qwen35_graph.hpp`, `../arcane/src/models/qwen35_mtp.hpp`). Zero weights downloaded; zero remote code executed.
- **Verdicts:**
  - **`#623` (Inkling Self-Spec LoRA):** **`STAGE 1 DEFER`** (clean `Apache-2.0` license and tiny `58.91 MiB` footprint, but inferior on B70 bandwidth to Arcane's already-shipped 5-layer parallel `inkling2_dflash2.hpp`).
  - **`#594` (NVlabs SoloSpec on Qwen3.8-27B):** **`STAGE 1 CONDITIONAL GO (RESEARCH / DEFER UNTIL ONE-PASS OR LICENSE SIGN-OFF)`** (code is `MIT`, high `9.41` tok/round upside vs MTP's `MAX_DRAFT=4` ceiling + up to `1.0 GiB` KV savings at 256K, but published checkpoint is **non-OSI `NVIDIA Open Model Agreement`** and two-pass doubles the 64-layer weight sweep on bandwidth-bound B70).

---

## 1. Pinned Artifact & License Audit

| Field | `#623` `tarat122/inkling-selfspec-p1-draft` | `#594` `NVlabs/SoloSpec` + `nvidia/Qwen3.8-27B-SoloSpec` |
| --- | --- | --- |
| **Pinned Repo / Commit** | HF `de258f0f3a5d298dfc1ea2e5fd876ac00308f71e` | GH `NVlabs/SoloSpec @ da016f3991ee0392d6876de5abee8eaa7bd7219` · HF `nvidia/Qwen3.8-27B-SoloSpec @ b535fa228a320ce81dd56e7faaef024eb8b93e3e` |
| **Base Target Model** | `thinkingmachines/Inkling-2-Mini @ fcd43a4241eb71e9f56f5f4d4bb125438cc613d9` (`Apache-2.0`) | `nvidia/Qwen3.8-27B-NVFP4 @ 482ca0f3832238542f8f5295dde86b5f22711d80` (PyTorch BF16 fallback: `Qwen/Qwen3.8-27B`, `Apache-2.0`) |
| **License (Code vs Weights)** | **`Apache-2.0`** (OSI open source — clean!) | **Code: `MIT`** (OSI) · **Checkpoint: `NVIDIA Open Model Agreement`** (**NON-OSI** custom terms!) |
| **Adapter Structure** | LoRA `r=64`, `alpha=128` (`scale=2.0`), `dropout=0.0`, `bias=none` | LoRA `r=128`, `alpha=256` (`scale=2.0`), `dropout=0.0`, `bias=none` + `LiteTree` scorer |
| **Exact Adapter Params & Bytes** | **`30,867,456` params** · `adapter_model.safetensors = 61,773,432 B` (**`58.91 MiB`**) | **`92,274,688` params** · `adapter_model.safetensors = 369,116,744 B` (**`352.02 MiB` FP32 / `176.01 MiB` BF16**) |
| **Extra Head / Scorer** | None (uses target LM head directly + n-gram copy router) | `litetree/head.safetensors`: **`8,279,929` params** (`33,121,060 B` = **`31.59 MiB` FP32 / `15.79 MiB` BF16**) |
| **Target Modules** | `120` attention modules across all `24` layers: `q_proj`, `k_proj`, `v_proj`, `relative_position_bias`, `o_proj` | `64` output projections (`128` tensors): `16` full-attn `o_proj` + `48` Gated DeltaNet `out_proj` |
| **Published Performance** | Eager HF on H200 (batch 1 greedy): **`1.92×`** on 300-item sealed test (`83.0%` vs `83.0%`), `1.93×` reasoning/code, `1.54×` chat (includes copy router) | SGLang on RTX PRO 6000 Blackwell Max-Q (NVFP4, 71 SPEED-Bench coding prompts): **`9.41` completed tokens / verify round** (two-pass); one-pass `402M` checkpoint *"coming soon"* |

---

## 2. Exact VRAM & KV-Cache Savings vs Arcane's Existing Drafters

| Target & Drafter Comparison | Drafter Weights VRAM | Private Drafter KV Cache | Scratch / Workspace | Total Extra VRAM | Savings vs Separate Drafter |
| --- | ---: | ---: | ---: | ---: | --- |
| **Inkling-2-Mini — Existing `inkling2_dflash2.hpp`** (`5` layers, `E=2304`, `F=6912`, `RING=4096`, `KVD=1024`) | `~350–600 MiB` (`Q4`/`Q8` + selector) | **`80.0 MiB`** (`2 × 5 × 4096 × 1024 × 2 B`) | `~100+ MiB` | **`~530–780 MiB`** | Baseline |
| **Inkling-2-Mini — `#623` Self-Spec LoRA** | **`58.91 MiB`** | **`0.0 MiB`** (shared target KV) | `~2 MiB` (rank-64 acts) | **`~61 MiB`** | **`~470–720 MiB` (`~88–92%` less VRAM, `100%` less KV)** |
| **Qwen3.8-27B — Existing `qwen35_mtp.hpp`** (`1` `nextn` layer, `E=5120`, `F=17408`, `4` KV heads × `256` HD FP16) | `~395 MiB` (`Q8_0`) / `~210 MiB` (`Q4_K`) | **`128 MiB` @ 32K · `512 MiB` @ 128K · `1,024 MiB` @ 256K** (`4 KiB/tok`) | `~32 MiB` | **`~555 MiB` @ 32K → `~1.45 GiB` @ 256K** | Baseline |
| **Qwen3.8-27B — `#594` Two-Pass SoloSpec (BF16)** | **`191.80 MiB`** (`176.01` LoRA + `15.79` LiteTree) | **`0.0 MiB`** (shared target KV + GDN state) | `~16 MiB` (rank-128 acts + GDN state copy) | **`~208 MiB`** (context-independent!) | **`~350 MiB` @ 32K → `~1.24 GiB` @ 256K (`100%` less drafter KV)** |

---

## 3. Exact LoRA Injection Points & Proposal-Only Row-Masking Contract in Arcane

### A. `#623` Inkling-2-Mini (`../arcane/src/models/inkling2_graph.hpp`)
- **Exact Arcane tensor mapping (`inkling2_graph.hpp` L502–507, L946–948):**
  - `q_proj` → `attn_q.weight` (`2304 -> 3072`), `k_proj` / `v_proj` → `attn_k.weight` / `attn_v.weight`, `relative_position_bias` → `attn_rel.weight` (`2304 -> 384`), `o_proj` → `attn_output.weight` (`3072 -> 2304`), across all `24` physical layers (`120` sites total).
- **Proposal-Only Contract:**
  - LoRA delta `Δy = (128/64) · B(A(x)) = 2.0 · B(A(x))` runs **only** when `pass == DraftSingleLoop` (`loop_num_passes = 1`).
  - During `pass == VerifyThreeLoop` (`loop_num_passes = 3`) and prefill, LoRA dispatch is skipped completely (`0.0` exact skip → bit-identical Lossless verification!).
- **Why `#623` Underperforms DFlash-2 on B70:**
  - A 1-loop draft pass still sweeps **all 24 full MoE + attention layers** sequentially to propose **1 token** (costing `~1/3` of a full target forward *per draft token*), whereas Arcane's already-shipped `inkling2_dflash2.hpp` runs **`5` dense layers** to propose **`7` tokens in parallel**! On memory-bandwidth-bound Arc Pro B70, sweeping 24 MoE layers per drafted token cannot beat 5 dense layers per 7 drafted tokens, unless VRAM is too constrained to hold DFlash-2's `~530–780 MiB`.

### B. `#594` NVlabs SoloSpec on Qwen3.8-27B (`../arcane/src/models/qwen35_graph.hpp`)
- **Exact Arcane tensor mapping (`qwen35_graph.hpp` L384, L642, L653, L1356, L1415, L2666):**
  - Only **2 projection types** across 64 layers (super clean injection surface!):
    1. `o_proj` (`16` full-attention layers) → `blk.<l>.attn_output.weight` (`qdim -> 5120`)
    2. `out_proj` (`48` Gated DeltaNet layers) → `blk.<l>.ssm_out.weight` (`v_dim -> 5120`)
- **Proposal-Only Row-Masking Contract:**
  - Two-pass SoloSpec strictly separates Pass 1 (`Draft`, LoRA ON, masked tokens, bidirectional block attention) from Pass 2 (`Verify`, LoRA OFF, causal attention).
  - For future **one-pass SoloSpec** (`402M` checkpoint, *"coming soon"*), a single forward batch packs `[verify_rows | draft_rows]`: the row-masking contract applies `Δy = (alpha/r) · B(A(x[row]))` **strictly to `row >= n_verify`** (exact `0` write to `row < n_verify`, preserving bit-identical Lossless target verification!).
- **Three Non-Trivial Engine Requirements in `qwen35_graph.hpp`:**
  1. **Bidirectional Block Attention Without KV Pollution:** The `16` full-attention layers must attend causally to `[0, pos)` committed prefix KV and **bidirectionally** across the `K` masked draft tokens, **without** writing draft K/V into the committed prefix cache.
  2. **48-Layer Gated DeltaNet State Isolation:** Draft rows flowing through the `48` GDN layers must read committed `ssm_state` into a scratch copy (never mutating committed `ssm_state`!). Arcane's `qwen35_graph.hpp` already implements `DC-GDN` state copy/rollback for MTP verify (L13), which can be reused.
  3. **Bandwidth Math on Single/Dual B70 (Two-Pass vs One-Pass vs MTP):**
     - On `1× B70` (`~450 GB/s`), one `27B Q4_K` (`~16 GB`) 64-layer sweep costs `~35 ms`.
     - **Existing 1-layer `Qwen35Mtp` (`MAX_DRAFT=4`):** `~2 ms` draft + `~35 ms` verify = `~37 ms`/round (`≤ 5` tokens/round → max `~135 tok/s` at 100% accept; typical `~3.2` accepted → `~86 tok/s`).
     - **Two-pass SoloSpec (`9.41` tok/round on coding):** `~35 ms` draft sweep + `~35 ms` verify sweep = `~70 ms`/round → `9.41 / 0.070 ≈ 134 tok/s` (**`~1.55×` over typical MTP on coding**, assuming GGUF acceptance matches NVFP4!).
     - **One-pass SoloSpec (when released):** Eliminates the second 64-layer weight sweep (`~38–42 ms`/round!) → **`> 200 tok/s` potential** while keeping `0 B` extra KV cache!

---

## 4. Honest Stage 1 Verdicts & Priority Recommendation

| Issue | Verdict | Key Reasons |
| --- | --- | --- |
| **`#623` (`tarat122/inkling-selfspec-p1-draft`)** | **`STAGE 1 DEFER`** | Clean `Apache-2.0` license and `~470–720 MiB` VRAM savings, **but** Arcane already ships parallel 5-layer `inkling2_dflash2.hpp`; 1-loop sequential drafting sweeps 24 MoE layers per drafted token (bandwidth-inferior on B70 unless VRAM-starved). |
| **`#594` (`NVlabs/SoloSpec` + `Qwen3.8-27B-SoloSpec`)** | **`STAGE 1 CONDITIONAL GO / DEFER PENDING LICENSE & ONE-PASS`** | Strong architectural fit (`2` clean LoRA sites `attn_output`/`ssm_out`, `0 B` extra KV vs `1 GiB` MTP KV at 256K, `9.41` tok/round coding upside). **Blocked/gated on:** (1) non-OSI `NVIDIA Open Model Agreement` sign-off for HF checkpoints (code is `MIT`), (2) verifying acceptance length on Arcane GGUFs (trained on NVFP4), and (3) tracking the upcoming **one-pass `402M` checkpoint**, which avoids doubling the 64-layer B70 weight sweep. |
