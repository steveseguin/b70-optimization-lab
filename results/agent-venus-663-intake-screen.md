# Agent-Venus-35BA3B Metadata-Only Intake & Placement Planner Screen (#663 Stage 1)

Metadata-only architecture, quant-type, chat/tool-template, and VRAM/host-PLE placement screen for **`inclusionAI/Agent-Venus-35BA3B`** (`bartowski/Agent-Venus-35BA3B-GGUF`) against Arcane's native `qwen4exp` graph (`arcane/src/models/qwen4_graph.hpp`).

> [!NOTE]
> **Strictly metadata-only Stage 1 screen — ZERO full weight downloads, ZERO remote code execution, ZERO GPU claims.** All tensor tables, quant types, dimensions, and chat-template diffs below were inspected directly from pinned Hugging Face JSON metadata and HTTP `Range` GGUF headers (`<= 16 MiB`).

## 1. Pinned Upstream Revisions & Artifacts

| Artifact | Repository & Pinned Commit SHA | Exact Size | Notes |
| --- | --- | ---: | --- |
| Upstream HF BF16 Checkpoint | `inclusionAI/Agent-Venus-35BA3B @ b462b7c093d38d35e2fb877cf90a160667fc4a34` | `113.65 GB` (`141` shards, `1,466` tensors) | `architectures: ["Qwen4MoeForConditionalGeneration"]`, `model_type: "qwen4_moe"` |
| GGUF `Q4_K_M` | `bartowski/Agent-Venus-35BA3B-GGUF @ 990cd140ac8e9fa6a793369818792e19c3d989fe` | `36,129,599,648 B` (`33.65 GiB` / `36.13 GB`) | `912` tensors, `general.architecture = "qwen4exp"`, `file_type = 15`, `imatrix` calibrated |
| GGUF `IQ4_XS` | `bartowski/Agent-Venus-35BA3B-GGUF @ c851f85043b1b617f42638578c31ad9e7c210896` | `32,227,365,024 B` (`30.01 GiB` / `32.23 GB`) | `912` tensors, `file_type = 30`, added after `990cd140` on `main` |
| Vision Projector `mmproj` | `bartowski/Agent-Venus-35BA3B-GGUF @ c851f85043b1b617f42638578c31ad9e7c210896` | `899,283,648 B` (`0.84 GiB` `f16`) / `902,822,592 B` (`bf16`) | `clip.projector_type = "qwen3vl_merger"`, `27` blocks, `1152` dim, `projection_dim = 2048` |

## 2. Exact Architecture, PLE, MTP, Vision, Quant-Type & Tool-Template Diff vs Base `Qwen4-35B-A3B`

Direct key-by-key GGUF header diff against verified `Qwen4-35B-A3B-UD-Q4_K_XL` (`general.architecture = "qwen4exp"`):

| Subsystem | Agent-Venus-35BA3B (`qwen4exp`) | Diff vs Base `Qwen4-35B-A3B` | Arcane Compatibility (`qwen4_graph.hpp` / `universal_server.py`) |
| --- | --- | --- | --- |
| **Core Trunk Geometry** | `40` trunk layers (`30` GDN `linear_attention` + `10` QSA `full_attention`, `interval=4`), `E=2048`, `256` experts (`top_k=8`, `ff=512`, `shared_ff=512`), `16` Q heads / `2` KV heads / `head_dim=256`, `HC=4` (`low_rank=256`), `ctx=1,048,576`, `vocab=248,320` | **0 diffs** across all `qwen4exp.*` GGUF metadata keys | **100% drop-in compatible** with `qwen4_graph.hpp` |
| **QSA MQA Indexer** | `compress_ratio=4` on all `10` trunk QSA layers + MTP layer `40`, `4` heads, `key_length=128`, `top_k=2048` | **0 diffs** | **100% compatible** |
| **External / Host PLE** | `qwen4exp.ple.layers = [1]`, `16` heads (`heads_per_ngram=8`, `ngram_size=3`, `conv_kernel=4`), `per_layer_token_embd.weight` shape `[128, 160,003,584]` (`~160.0M` rows) | **0 diffs** in geometry/multipliers/offsets; `Q4_K_M` stores PLE in **`Q5_0` (`13.113 GiB`, `38.98%`)**, `IQ4_XS` stores PLE in **`Q4_0` (`10.729 GiB`, `35.76%`)** | **100% compatible** (`dequant_row()` supports `Q4_0`/`Q5_0` via NVMe/host gather & Linux `--ple-vram` planner `L11397-11520`) |
| **MTP Layer (`blk.40`)** | `1` hybrid `full_attention` MTP layer (`30` tensors, `0.453 GiB`, `Q4_0` weights + `BF16`/`F32` norms) | **0 diffs** in topology (`qwen4exp.block_count=41`, `nextn_predict_layers=1`) | **100% compatible** (`qwen4_graph.hpp` inline MTP + DFlash-2) |
| **Vision (`mmproj`)** | `qwen4_moe_vision` / `qwen3vl_merger`, `depth=27`, `hidden=1152`, `heads=16`, `patch=16`, `spatial_merge=2`, `out=2048`, `deepstack=[]`, `image_token_id=248056` | **0 diffs** vs Qwen4 vision config | **100% compatible** with existing Qwen4/Qwen3-VL vision path (`+0.84 GiB` `f16`) |
| **Quant Types** | **`Q4_K_M`:** `Q4_K` (`15.469 GiB`) + `Q5_K` (`1.719 GiB`) MoE, `Q5_0` PLE (`13.113 GiB`), `Q8_0` attn/GDN/embed/head (`2.752 GiB`), `Q4_0` MTP (`0.449 GiB`). **`IQ4_XS`:** `IQ4_XS` MoE (`15.938 GiB`), `Q4_0` PLE (`10.729 GiB`), `Q8_0` attn/GDN/embed/head (`2.752 GiB`), `Q4_0` MTP (`0.449 GiB`) | `Q4_K_M` matches verified B70 `Q4_K`/`Q5_K`/`Q8_0` DPAS fast paths; `IQ4_XS` routes MoE through `xe2_iquant_gguf.hpp` (`gate_typed<GGML_IQ4_XS>` / `down_typed<GGML_IQ4_XS>`) | **Both supported** in `qwen4_graph.hpp:5442` & `xe2_iquant_gguf.hpp`; **`Q4_K_M` preferred** for first B70 qualification (native K-quant XMX path) |
| **Tokenizer & Tool Template** | `Qwen4Tokenizer` (`gpt2`/`qwen4` pre-tokenizer, `eos_token_id=248046` `<|im_end|>`, `<tool_call><function=...><parameter=...></function></tool_call>`) | **2 template diffs (`27` diff lines):** (1) publisher GGUF template raises default `reasoning_effort` `'high' -> 'xhigh'`; (2) `<|im_start|>assistant\n<think>` moved before `{%- generation -%}` (closing `</think>` when `effort == 'off'`). Tool tags identical | **Compatible** with `universal_server.py` `chatml_qwen` tool parser; **important chat-default mismatch (see §2.1 below):** `universal_server.py` formats `qwen4exp` via `_resolve_reasoning_effort` (`L3247-3283`) + `format_chat_segments` (`L14165-14171`), NOT the embedded GGUF template, so unset `reasoning_effort` resolves to `'off'` and `enable_thinking=true` resolves to `'high'` (not `'xhigh'`). |

### 2.1 Concrete `universal_server.py` `qwen4exp` Chat-Default Mismatch (`L3247-3283` & `L14165-14171`)

Audited directly against [`arcane/serve/universal_server.py`](../arcane/serve/universal_server.py):
- In the chat formatter dispatch (`L14165-14171`), `eng.arch == "qwen4exp"` does **not** execute the embedded GGUF `tokenizer.chat_template`; it routes through `effort = "off" if json_cmd is not None else _resolve_reasoning_effort(req)` and `format_chat_segments(...)`.
- In `_resolve_reasoning_effort(req)` (`L3247-3283`):
  - **Unspecified `reasoning_effort` and `enable_thinking`:** resolves to **`"off"`** (never silently raised).
  - **`enable_thinking=true` without an explicit `reasoning_effort`:** resolves to **`"high"`** (NOT Agent-Venus's publisher default **`"xhigh"`**).
  - **Constrained / JSON grammar mode (`json_cmd is not None`):** forces **`"off"`** (`L14166`).
- **Required operational rules for Stage 2 & future changes:**
  1. Matched Stage 2 Agent-Venus benchmarks **must** pass explicit `reasoning_effort="xhigh"` (e.g., via `chat_template_kwargs` or `reasoning.effort`) when comparing against publisher defaults.
  2. Any future per-model default override for Agent-Venus in `universal_server.py` **must** preserve base `Qwen4` (`"off"` default when unspecified) **and** preserve grammar-mode forced `"off"`.

## 3. Exact GGUF Tensor Breakdown (GPU-Resident vs External/Host PLE)

Parsed directly from the pinned `912`-tensor GGUF headers:

| Tensor Role | `Q4_K_M` (`@ 990cd140`) | Share | `IQ4_XS` (`@ c851f850`) | Share | Placement in `qwen4_graph.hpp` |
| --- | ---: | ---: | ---: | ---: | --- |
| `per_layer_token_embd.weight` (PLE table) | **13.113 GiB** (`Q5_0`) | 38.98% | **10.729 GiB** (`Q4_0`) | 35.76% | **External NVMe / host cache** (default) or Linux `--ple-vram` (`L11397`) |
| `moe_routed_exps` (256 experts × 40 layers) | 17.188 GiB (`Q4_K` + `Q5_K`) | 51.10% | 15.938 GiB (`IQ4_XS`) | 53.12% | GPU VRAM (sharded across TP) |
| `qsa_attn` (10 full-attn layers + indexer) | 1.185 GiB (`Q8_0`/`F32`) | 3.52% | 1.185 GiB (`Q8_0`/`F32`) | 3.95% | GPU VRAM (sharded across TP) |
| `lm_head` (`output.weight`) | 0.503 GiB (`Q8_0`) | 1.50% | 0.503 GiB (`Q8_0`) | 1.68% | GPU VRAM (vocab-sharded across TP) |
| `token_embd.weight` | 0.503 GiB (`Q8_0`) | 1.50% | 0.503 GiB (`Q8_0`) | 1.68% | GPU VRAM (replicated) |
| `mtp_blk40` (30 tensors) | 0.453 GiB (`Q4_0`/`BF16`/`F32`) | 1.35% | 0.453 GiB (`Q4_0`/`BF16`/`F32`) | 1.51% | GPU VRAM (sharded / rank-0 local) |
| `gdn_ssm` (30 linear-attn layers) | 0.267 GiB (`Q8_0`/`F32`) | 0.79% | 0.267 GiB (`Q8_0`/`F32`) | 0.89% | GPU VRAM (sharded across TP) |
| `hyper_conn` + `moe_shared_exp` + `gpu_ple_proj` + norms | 0.425 GiB | 1.26% | 0.425 GiB | 1.42% | GPU VRAM (small replicated/sharded) |
| **Total Tensor Payload** | **33.638 GiB** (`36.12 GB`) | 100.0% | **30.004 GiB** (`32.22 GB`) | 100.0% | — |
| **GPU-Resident Weights (External/Host PLE)** | **20.525 GiB** | 61.02% | **19.275 GiB** | 64.24% | `1× B70` static weight footprint |
| **GPU-Resident Weights / Card (`TP=2`)** | **10.664 GiB/card** | — | **10.039 GiB/card** | — | `0.803 GiB` replicated + half of sharded weights |

## 4. Static Runtime VRAM & `--ple-vram` Placement Estimate (`32K` & `128K` on `1× B70` vs `2× B70 TP=2`)

> [!IMPORTANT]
> **Static planning estimate only.** At runtime on Linux B70, `ple_vram_init` in `arcane/src/models/qwen4_graph.hpp` (`L11397-11520`) does **not** use this static table — it queries live `free_vram` after model/KV/workspace allocation and subtracts `B70_MEM_RESERVE_MB` (`512 MiB`), `B70_PLE_VRAM_MARGIN_MB` (`512 MiB`), and live PLE gather scratch before selecting how many heads fit. Actual `partial` head counts on a live host will reflect real driver/allocator overhead and live free VRAM.

Audited from `qwen4_graph.hpp` (`finish_init_runtime_buffers` `L4587-4780`, `ple_vram_init` `L11397-11520`):
- **FP16 KV cache (`10` trunk QSA + `1` MTP = `11` full-attn layers, `n_kv_heads = 2`, `head_dim = 256` -> `2.0 KiB/tok/layer` = `22.0 KiB/tok`):**
  - `32K`: **`0.688 GiB`** (`1× B70`; `0.625 GiB` without MTP) · **`0.344 GiB/card`** (`TP=2`).
  - `128K`: **`2.750 GiB`** (`1× B70`; `2.500 GiB` without MTP) · **`1.375 GiB/card`** (`TP=2`).
- **QSA MQA Indexer K-cache (`compress_ratio = 4`, `1` KV head × `128` dim × FP16 = `64 B/tok/layer` × `11` layers):**
  - `32K`: **`0.021 GiB`** (`22.0 MiB`) · `128K`: **`0.086 GiB`** (`88.0 MiB`).
- **GDN Recurrent State (`30` layers; `conv` `[8192×3]` FP32 = `2.81 MiB`/slab + `ssm` `[32×128×128]` = `30.0 MiB`/slab FP16 default / `60.0 MiB`/slab FP32):**
  - `2` slabs (MTP / DC-GDN): **`0.064 GiB`** (`65.6 MiB`) FP16 default (`0.123 GiB` FP32); halves per card on `TP=2`.
- **Workspace + Driver/Allocator Overhead + Guardrails (static budget):**
  - Activation/prefill/logits/MoE scratch (`~1.0–1.5 GiB` per card, budgeted conservatively as **`1.50 GiB`** below) plus `qwen4_graph.hpp:11417-11418` `--ple-vram` guardrails (`B70_MEM_RESERVE_MB = 512 MiB` + `B70_PLE_VRAM_MARGIN_MB = 512 MiB` = **`1.00 GiB`** kept free, plus live gather scratch).

| Configuration (`32.00 GiB` B70/card, Static Est.) | GPU Weights / Card | FP16 KV + IdxK + GDN | Scratch Est. | Static Total VRAM (NVMe/Host PLE) | Static Free VRAM / Card | Static `--ple-vram` Estimate (`L11442`, live uses `free_vram - reserve - margin - gather`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **`1× B70` · `Q4_K_M` · `32K`** | 20.53 GiB | 0.77 GiB | 1.50 GiB | **22.80 GiB** | **~9.20 GiB** | **FITS** with NVMe/host PLE; `--ple-vram=full` (`13.11 GiB`) **NO-GO**; `partial` fits `~10/16` heads (`~8.2 GiB` usable) |
| **`1× B70` · `Q4_K_M` · `128K`** | 20.53 GiB | 2.90 GiB | 1.50 GiB | **24.93 GiB** | **~7.07 GiB** | **FITS** with NVMe/host PLE; `--ple-vram=full` **NO-GO**; `partial` fits `~7/16` heads (`~6.0 GiB` usable) |
| **`1× B70` · `IQ4_XS` · `32K`** | 19.28 GiB | 0.77 GiB | 1.50 GiB | **21.55 GiB** | **~10.45 GiB** | **FITS** with NVMe/host PLE; `--ple-vram=full` (`10.73 GiB` + `1.0 GiB` reserve/margin) **NO-GO**; `partial` fits `~14/16` heads |
| **`1× B70` · `IQ4_XS` · `128K`** | 19.28 GiB | 2.90 GiB | 1.50 GiB | **23.68 GiB** | **~8.32 GiB** | **FITS** with NVMe/host PLE; `--ple-vram=full` **NO-GO**; `partial` fits `~10–11/16` heads |
| **`2× B70 TP=2` · `Q4_K_M` · `32K`** | 10.66 GiB | 0.40 GiB | 1.50 GiB | **12.56 GiB** | **~19.44 GiB** | **`--ple-vram=full` FITS CLEANLY** (`+6.56 GiB/card` -> `~19.1 GiB/card`, **`>12.8 GiB/card`** free!) |
| **`2× B70 TP=2` · `Q4_K_M` · `128K`** | 10.66 GiB | 1.50 GiB | 1.50 GiB | **13.66 GiB** | **~18.34 GiB** | **`--ple-vram=full` FITS CLEANLY** (`+6.56 GiB/card` -> `~20.2 GiB/card`, **`>11.7 GiB/card`** free!) |
| **`2× B70 TP=2` · `IQ4_XS` · `32K`** | 10.04 GiB | 0.40 GiB | 1.50 GiB | **11.94 GiB** | **~20.06 GiB** | **`--ple-vram=full` FITS CLEANLY** (`+5.36 GiB/card` -> `~17.3 GiB/card`, **`>14.6 GiB/card`** free!) |
| **`2× B70 TP=2` · `IQ4_XS` · `128K`** | 10.04 GiB | 1.50 GiB | 1.50 GiB | **13.04 GiB** | **~18.96 GiB** | **`--ple-vram=full` FITS CLEANLY** (`+5.36 GiB/card` -> `~18.4 GiB/card`, **`>13.5 GiB/card`** free!) |

*(Adding optional vision `mmproj-f16` adds `+0.84 GiB` on rank 0 — comfortably within headroom in every configuration above.)*

## 5. Honest Stage 1 Metadata-Only Verdict

- **Verdict:** **`STAGE 1 METADATA GO` for B70 Stage 2 live intake (zero C++ graph blockers detected).**
- **Primary candidate for Stage 2 live B70 test:** `bartowski/Agent-Venus-35BA3B-GGUF @ 990cd140` **`Agent-Venus-35BA3B-Q4_K_M.gguf` (`36.13 GB`)** — `0` architectural diffs vs base `Qwen4-35B-A3B` (`qwen4exp`), native K-quant DPAS MoE fast path, fits cleanly on **`1× 32 GiB B70`** at `32K` (`~22.8 GiB`) and `128K` (`~24.9 GiB`) with default NVMe/host PLE, and fits **`--ple-vram=full` (all 16/16 PLE heads in VRAM)** on **`2× B70 TP=2`** (`~19.1–20.2 GiB/card`).
- **Secondary candidate:** `bartowski/Agent-Venus-35BA3B-GGUF @ c851f850` **`Agent-Venus-35BA3B-IQ4_XS.gguf` (`32.23 GB`)** — `1.25 GiB` lighter in GPU weights and `2.38 GiB` lighter in PLE (`Q4_0`), allowing `~14/16` PLE heads via `B70_PLE_VRAM=partial` on `1× B70` at `32K`, at the trade-off of routing MoE through `xe2_iquant_gguf.hpp` instead of K-quant DPAS.
- **Stage 2 verification checklist (once a B70 host pulls weights):**
  1. Confirm clean load, greedy coherence, MTP acceptance, and `0` GPU faults on `1× B70` (NVMe/host PLE + `partial` PLE) and `2× B70 TP=2` (`--ple-vram=full`).
  2. Verify `universal_server.py` tool-call parsing and `<think>` open-tag handling under explicit `reasoning_effort="xhigh"` (required because `qwen4exp` defaults to `"off"` when unspecified and `"high"` for bare `enable_thinking=true`; see §2.1) as well as `effort="off"` and constrained grammar mode.
  3. Optionally verify `mmproj-Agent-Venus-35BA3B-f16.gguf` GUI/screenshot image input on `1× B70`.
