# Issue #648 — `NVIDIA-Nemotron-Labs-Dory2.0-4B` Elastic Loops & Self-Spec Metadata-Only Intake Screen (Stage 1)

**Date:** 2026-12-30  
**Scope:** Strictly **zero weight downloads** and **zero remote code execution**. All facts verified directly from pinned Hugging Face JSON/README metadata, a `128 KiB` HTTP Range GGUF v3 header parse (`bytes=0-131071` of `8,243,634,912 B`), a `128 KiB` HTTP Range safetensors shard-1 header peek, and Arcane's local source tree ([`arcane/src/models/nemochonk_ops.hpp`](../arcane/src/models/nemochonk_ops.hpp), [`arcane/src/models/inkling2_graph.hpp`](../arcane/src/models/inkling2_graph.hpp), [`arcane/include/loaders/gguf.hpp`](../arcane/include/loaders/gguf.hpp)).

---

## 1. Pinned Artifacts & License

| Artifact | Pinned Repo / Revision | License | Exact Metadata Size / Count |
| :--- | :--- | :--- | :--- |
| **BF16 Safetensors** | `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16` @ `9707c00c3ead134b9aa301a8ee568b03607e25a3` | **`OpenMDW-1.1`** | `8,232,405,632 B` (`7.67 GiB`, `~4.12B` params), `2` shards, `774` tensors |
| **BF16 GGUF** | `nvidia/NVIDIA-Nemotron-Labs-Dory2.0-4B-GGUF` @ `a08b6fd522cfca5b2a5d63cb075073da944125c9` | **`OpenMDW-1.1`** | `NVIDIA-Nemotron-Labs-Dory2.0-4B-BF16.gguf`, `8,243,634,912 B` (`8.24 GB` / `7.68 GiB`), GGUF v3, `774` tensors, `49` KV keys |
| **Paper / Blog** | `arXiv:2610.12582` (*One Model to Loop Them All: Elastic Latent Recurrence*) | — | Released 2026-12-22; NVFP4 + NVFP4-GGUF variants also published |

---

## 2. Exact Architecture, Elastic-Loop Recurrence & Self-Spec Contract

Verified directly from `config.json` and the `49`-key GGUF v3 header (`general.architecture = "dory2"`, `general.file_type = 32` BF16):

### A. Core Dimensions & Layer Topology (`52` Physical Layers)

- **Dimensions:** `vocab_size = 131072` (`tie_word_embeddings = false`), `hidden_size = 3072`, `intermediate_size = 12288`, `hidden_act = "relu2"` (non-gated 2-matrix `up_proj [12288,3072]` + `down_proj [3072,12288]`), `max_position_embeddings = 262144` (`256K`), `rms_norm_eps = 1e-5`, `bos = 1`, `eos = pad = 11`, tokenizer `gpt2 / pixtral`.
- **Layer pattern (`dory2.layer_pattern = "M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M*-M-M-M-M*-M-M-M-M-"`):**
  - **`23` Gated DeltaProduct (GDP) `linear_attention` layers** (`M`)
  - **`23` squared-ReLU (`relu2`) MLP layers** (`-`)
  - **`6` full GQA attention layers** (`*`, indices `5, 12, 19, 26, 33, 42`): `24` Q heads, `8` KV heads, `head_dim = 128`.
- **Gated DeltaProduct (`r = 3` Householder steps):**
  - `linear_num_value_heads = 96` (`dory2.ssm.time_step_rank = 96`), `linear_value_head_dim = 32` (`inner_size = 3072`), `linear_num_key_heads = 8` (`dory2.ssm.group_count = 8`), `linear_key_head_dim = 64` (`dory2.ssm.state_size = 64`), `linear_conv_kernel_dim = 4`, **`linear_num_householder = 3`** (`dory2.ssm.householder_count = 3`).
  - Exact shard-1 tensor shapes per GDP layer: `q_proj [512, 3072]`, `k_proj [1536, 3072]` (`3 × 8 × 64`), `v_proj [9216, 3072]` (`3 × 96 × 32`), `conv1d [11264, 1, 4]` (`512 + 1536 + 9216`), `a_proj [96, 3072]`, `b_proj [288, 3072]` (`3 × 96`), `z_proj [3072, 3072]`, `out_proj [3072, 3072]`, `A_log [96]`, `dt_bias [96]`, `norm [3072]`.

### B. Elastic Latent Recurrence (ELR) & Per-Loop vs Last-Loop State Contract

- **Physical partition (`52 = 14 + 24 + 14`):**
  - `n_input_layers = 14` (`0..13`: `2` full-attn at `5, 12`, `7` GDP, `5` MLP)
  - **`n_recurrent_layers = 24`** (`14..37`: **`3` full-attn at `19, 26, 33`**, `10` GDP, `11` MLP) — **executed `k in {1, 2, 3, 4}` times per request**! Effective depth scales `52 → 76 → 100 → 124` layers without adding parameters.
  - `n_output_layers = 14` (`38..51`: `1` full-attn at `42`, `6` GDP, `7` MLP)
- **Loop conditioning & input mixing (10 extra tensors on EVERY recurrent layer `14..37`):**
  - `dory2.loop_conditioning.hidden_size = 256`, `dory2.loop_conditioning.max_loops = 4`, `dory2.loop_adapter_rank = 256`, `dory2.loop_input_mixing = true` (adds `h^{in}` back on every loop iteration).
  - Exact per-recurrent-layer tensors (`model.layers.{14..37}.loop_conditioning.*`): `adapter_gate.{weight,bias}`, `beta_head.{weight,bias}`, `gamma_head.{weight,bias}`, `gate_head.{weight,bias}`, `down_proj.weight`, `up_proj.weight`.
- **Recurrent KV / GDP Cache Modes:**
  - **`per_loop` (GGUF default `dory2.recurrent_kv_cache_mode = per_loop`):** Each loop `i in 0..k-1` maintains its own KV & GDP state for the `24` recurrent layers → at `K=4`, `2 + 4×3 + 1 = 15` logical attention KV caches (`60 KiB/tok` FP16) and `7 + 4×10 + 6 = 53` logical GDP states (`39.75 MiB` FP32).
  - **`last_loop` (memory-efficient mode):** Keeps a single KV cache per physical recurrent attention layer (`6` logical caches = `24 KiB/tok` FP16 regardless of `K`, `2.5×` smaller KV at `K=4`).
- **Self-Speculative Decoding Contract:**
  - Same single `4B` checkpoint drafts tokens at **`K = 1`** (`52` layers, `0` extra draft weights) and verifies drafted blocks at **`K in {2, 3, 4}`** (`76 / 100 / 124` layers). Requires clean snapshot/rollback of BOTH the `per_loop` GDP states and KV cache upon draft rejection, plus batched `M > 1` loop-conditioned verify execution.

---

## 3. Exact Unsupported Loader & Kernel Deltas vs Arcane

| Subsystem | Dory 2.0 Requirement | Existing Arcane Support | Gap Severity |
| :--- | :--- | :--- | :--- |
| **GGUF metadata** | `general.architecture = "dory2"` + `15` new `dory2.*` keys (`input/recurrent/output_layer_count`, `num_loops`, `layer_pattern`, `recurrent_kv_cache_mode`, `loop_*`, `ssm.householder_count`) | [`gguf.hpp`](../arcane/include/loaders/gguf.hpp) has no `dory2` parser | **New** (low effort) |
| **Asymmetric GQA-style GDP `r=3`** | `8` key heads × `64`, `96` value heads × `32` (`12:1` V:K ratio), `r=3` Householder updates, `b_proj[288]`, `conv1d[11264,1,4]`, `z_proj` output gate | [`nemochonk_ops.hpp`](../arcane/src/models/nemochonk_ops.hpp#L62-L73) implements `r=3` GDP, but hardcodes symmetric `24` heads (`hd_k=128, hd_v=64`) with NemoChonk HC-3 fusion | **High** (net-new parameterized GQA-GDP `r=3` decode + chunked-prefill kernel) |
| **Elastic loop conditioning + `h^{in}` mixing** | Per-layer rank-`256` low-rank adapter (`down_proj`/`up_proj` + `adapter_gate`) + FiLM modulation (`gamma_head`/`beta_head`/`gate_head`) conditioned on `(loop_idx, loop_budget)` + `loop_input_mixing` | [`inkling2_graph.hpp`](../arcane/src/models/inkling2_graph.hpp) (`inkling2_loop`) has no FiLM/rank-256 loop adapters or dynamic per-request `K in 1..4` | **High** (net-new execution loop & adapter ops) |
| **Multi-loop KV/GDP indexing & `K=1→K=4` self-spec** | Dynamic `per_loop` (`15` attn / `53` GDP) vs `last_loop` (`6` attn) cache layout + `K=1` draft / `K=4` verify rollback | No existing Arcane model does loop-indexed self-speculation | **High** (net-new scheduler & rollback state) |

---

## 4. Exact Static VRAM Fit (`1× 32 GiB B70` & `Xe-LPG` Shared RAM)

- **FP16 KV per token:**
  - `last_loop` (`6` attn × `8` KV heads × `2` × `128` × `2 B`): **`24.0 KiB/tok`** → **`0.75 GiB`** (`32K`), **`3.00 GiB`** (`128K`).
  - `per_loop` at `K=4` (`15` attn): **`60.0 KiB/tok`** → **`1.875 GiB`** (`32K`), **`7.50 GiB`** (`128K`).
- **GDP Recurrent State (`96 × 64 × 32 × 4 B = 0.75 MiB` FP32 / logical layer):** `17.25 MiB` (`K=1`, `23` layers) / `39.75 MiB` (`per_loop` `K=4`, `53` logical layers) + `~1–2 MiB` conv1d state.

| Precision | Weight Size | `32K` (`last_loop` / `per_loop K=4`) | `128K` (`last_loop` / `per_loop K=4`) | `1× B70` (`31.39 GiB` usable) | `Xe-LPG` (`~15 GiB` practical budget) |
| :--- | ---: | ---: | ---: | :---: | :---: |
| **`Q4_K_M` (`~4.5 bpw`)** | `~2.35 GiB` | `3.6 / 4.8 GiB` | `5.9 / 10.4 GiB` | **YES (`> 21 GiB` free)** | **YES (`~4.6–10.2 GiB` free)** |
| **`Q8_0` (`~8.5 bpw`)** | `~4.15 GiB` | `5.4 / 6.6 GiB` | `7.7 / 12.2 GiB` | **YES (`> 19 GiB` free)** | **YES (`~2.8–8.4 GiB` free)** |
| **`BF16` (`16 bpw`)** | `7.68 GiB` | `9.0 / 10.1 GiB` | `11.2 / 15.7 GiB` | **YES (`> 15.6 GiB` free)** | Tight at `128K per_loop`; fits `32K` |

*(Totals include `~0.5 GiB` activations/scratch and `0.04 GiB` GDP state.)*

---

## 5. Honest Stage 1 Loader-Gap & Priority Verdict

- **Verdict: `STAGE 1 DEFER` (Lower Priority Than Cascade-3 `#647`, Muse, and DeepSeek-V4.1).**
- **Why DEFER despite strong 4B reasoning scores & tiny VRAM footprint:**
  1. **High custom engineering cost for a single novel family:** Unlike `nemotron_h` (`#647`, which unlocks Cascade-2, Cascade-3, and Nemotron-3-Nano together), Dory 2.0 requires **four net-new subsystems** (asymmetric `96V/8K` GDP `r=3` kernel, per-layer rank-256 loop adapters + FiLM conditioning + `loop_input_mixing`, `per_loop`/`last_loop` multi-loop KV/GDP state manager, and `K=1→K=4` self-speculation rollback).
  2. **Decode compute multiplier:** Running `K=4` executes `124` effective layers (`2.38×` compute per token vs `K=1`), so practical `tok/s` on `Xe-LPG` or `1× B70` depends heavily on implementing the `K=1 → K=4` self-speculative verify path (not just a basic `K=4` forward pass).
  3. **Upstream GGUF contract still maturing:** `dory2.recurrent_kv_cache_mode = per_loop` is currently pinned in the GGUF header while `last_loop` KV caching and self-speculation flags are still evolving in upstream `llama.cpp`.
- **Revisit trigger:** Promote to Stage 2 once (a) upstream `llama.cpp` locks `dory2` `last_loop` + self-spec semantics, and (b) higher-leverage production lanes (`#647` Cascade-3 / Muse / DeepSeek-V4.1) clear. If promoted, its `~3.6–6.6 GiB` `Q4/Q8` footprint makes it an outstanding future **high-reasoning `Xe-LPG` laptop/desktop model**.
