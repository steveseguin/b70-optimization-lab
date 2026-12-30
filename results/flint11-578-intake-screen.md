# Stage 1 Intake Screen: Recursive Flint 1.1 (`40B-A2.5B`, `Apache-2.0`) for Single-B70 Coding Agents (`#578`)

- **Date:** 2026-12-30
- **Issue:** `#578` — Strictly zero-download, zero-remote-code Stage 1 metadata, architecture-diff, exact real GGUF artifact-size, and `1× 32 GiB B70` VRAM+KV fit screen for `RecursiveSI/flint-v1.1` + `unsloth/flint-v1.1-GGUF`.
- **Verdict:** **`STAGE 1 GO` (HIGH STRATEGIC VALUE & LOW IMPLEMENTATION EFFORT)** — Clean `Apache-2.0` license, elite single-B70 coding-agent scores (`76.6%` SWE-bench Verified, `91.5%` SWE-bench Pro v2, `64.5%` Terminal-Bench 2.1, only `1.2 pt` 4-bit drop, `≤ 0.4%` tool-call error), real `UD-Q4_K_XL` (`23.381 GiB`) fits `1× B70` at `128K` FP16 KV with **`+3.44 GiB` free** (`UD-Q3_K_XL` `17.271 GiB` fits full `262K` FP16 KV with **`+6.05 GiB` free**), and **zero net-new recurrent kernels are needed** (pure Transformer: GQA `hd=128` + SWA-513/NoPE + learnable `softmax_offset` attention sink + `256`-expert SwiGLU MoE + XML tool parser).

---

## 1. Pinned Artifacts, License & Published Coding-Agent Benchmarks

| Artifact | Pinned Repo / Commit SHA | License | Exact Repo Size / Notes |
| --- | --- | --- | --- |
| **Official BF16 Checkpoint** | `RecursiveSI/flint-v1.1 @ db1fdc0fbffecf3b1df4fa2b0d44b75e5237e469` | **`Apache-2.0`** (OSI open source) | `79,575,138,064 B` (`74.11 GiB` BF16, `15` shards, `36,734` tensors) |
| **Unsloth GGUF Pack** | `unsloth/flint-v1.1-GGUF @ 3a53d35c54c9cc25c24d535df4d262e10ab04b33` | **`Apache-2.0`** | Exact real GGUF byte sizes verified below (zero theoretical bpw guesses!) |

### Published Coding-Agent Benchmarks (from pinned `README.md`, `temp=1.0`, `top_p=0.95`, `top_k=20`)
- **SWE-bench Pro v2:** `91.5%` · **SWE-bench Verified:** `76.6%` · **Terminal-Bench 2.1:** `64.5%` · **MCP-Atlas (filtered):** `66.8%` · **WideSearch:** `66.6%` · **IFEval:** `96.2%`.
- **Tool-calling & 4-bit robustness:** `91.0%–93.5%` solve rate with `≤ 0.4%` unexecutable tool-call errors across 6 coding harnesses (Pi, Mini-SWE-Agent, Claude Code, Cline, Codex); 4-bit quantization drops solve rate by only **`1.2 pts`** (`92.0% → 90.8%`, `0.0%` 4-bit tool errors).

---

## 2. Exact Architecture (`config.json`, `model.safetensors.index.json`, `chat_template.jinja`) & Diff vs Arcane Loaders

### A. Exact `FlintForCausalLM` (`model_type = "flint"`) Geometry
- **Parameters:** `39.8B` total / `~2.5B` active per token (including output head).
- **Trunk & Vocab:** `hidden_size = 2048`, `vocab_size = 150,144`, `tie_word_embeddings = false`, `max_position_embeddings = 262,144` (`262K`), `rms_norm_eps = 1e-6`, `hidden_act = "silu"`.
- **49 Layers (`layer_types`, `no_rope_layer_indices`, `mlp_only_layers`):**
  - **Attention (`32` Q heads, `4` KV heads, `G = 8`, `head_dim = 128`, `q_norm` + `k_norm`, `attention_bias = false`):**
    - **`35` local sliding-window layers:** `sliding_window = 513` (current token + `512` preceding), RoPE `theta = 10000.0`.
    - **`14` global full-attention NoPE layers:** indices `[0, 1, 5, 9, 13, 17, 21, 25, 29, 33, 37, 41, 45, 48]` (`no_rope_layer_indices`, **no RoPE applied**!).
    - **Learnable attention sink:** `softmax_type = "learnable"`, per-layer tensor `model.layers.<l>.self_attn.softmax_offset` (one scalar per query head added as a virtual sink logit in attention softmax!).
  - **FFN / MoE:**
    - **`2` dense layers (`mlp_only_layers = [0, 1]`):** SwiGLU `intermediate_size = 6144`.
    - **`47` MoE layers (`2..48`):** `256` routed experts, **`num_experts_per_tok = 6`**, `moe_intermediate_size = 512`, `1` shared expert (`shared_expert_intermediate_size = 1024`), **`router_score_function = "sigmoid"`**, `norm_topk_prob = true`.
- **Native Tool Template (`chat_template.jinja`, `2,328 B`):**
  - Special tokens: `bos = 150000 (<|begin_of_text|>)`, `eos = [150001 (<|end_of_text|>), 150003 (<|user|>), 150005 (<|observation|>), 150018]`, `<|system|>`, `<|developer|>`, `<|assistant|>`, `<think>...</think>`.
  - Native XML tool format: `<tools>...</tools>`, `<tool_call>{fn}<arg_key>{k}</arg_key><arg_value>{v}</arg_value></tool_call>`, `<|observation|><tool_response>...</tool_response>`.

### B. Exact Architecture Diff vs Arcane's Existing Loaders (`../arcane/src/models/model_factories.hpp`)

Unlike Cascade-3 (`#647`, which requires net-new Mamba-2 SSD recurrent kernels), **Flint 1.1 is a 100% pure Transformer** with very high reuse of existing Arcane Xe2 kernels:

| Flint 1.1 Component | Closest Existing Arcane Kernel / Loader | Engineering Delta Required |
| --- | --- | --- |
| **GQA `32Q / 4KV` (`G=8`, `hd=128`) + `q_norm`/`k_norm`** | Existing `xe2_gqa_splitk.hpp`, `muse_glimmer_fa2_128.hpp`, `xe2_ops.hpp` (plus ideal `100%` utilization for `#580` direct F16 DPAS!) | **Direct reuse** |
| **Learnable attention sink (`softmax_offset`)** | Existing GQA/FA2 online-softmax denominator (`m`, `l`) | **Small (~15 LOC):** fold per-head scalar `softmax_offset[h]` as a virtual zero-value sink entry in online softmax (`m = max(m, sink); l += exp(sink - m)`) |
| **`35` SWA-513 (RoPE) + `14` Global (NoPE) layer pattern** | Existing `muse` / `gemma4` SWA ring + full-attention hybrid dispatch | **Small:** per-layer `use_rope` flag (`false` for `no_rope_layer_indices`) + `1024`-row SWA ring (`513` window) |
| **`2` Dense (`6144`) + `47` MoE (`256E`, top-`6`, `512` FF, `1024` shared, `sigmoid` router)** | Existing `xe2_kquant_moe_dpas_m8.hpp` / `xe2_iq12_moe_dpas_m8.hpp` / `qwen35` & `qwen4` MoE + shared expert + sigmoid routing | **Direct reuse** (new small `flint` graph TU + GGUF arch `"flint"` mapping in `gguf.hpp`) |
| **XML Tool Template (`<tool_call><arg_key><arg_value>`)** | Existing XML tool parsers in `arcane/serve/` | **Small:** add Flint XML tool-call dialect parser + stop tokens `[150001, 150003, 150005, 150018]` |

---

## 3. Exact Real Unsloth GGUF Artifact Sizes & `1× 32 GiB B70` Static VRAM + FP16 KV Fit

- **Usable `1× B70` VRAM:** `32,656 MiB - 512 MiB` reserve = **`31.39 GiB`**.
- **Exact FP16 KV Cache Footprint (`2 × 4 KV heads × 128 hd × 2 B = 2,048 B = 2.0 KiB/tok/layer`):**
  - **`14` Global NoPE layers (`28.0 KiB/tok`):**
    - `32K` (`32,768` tok): **`0.875 GiB`** (`896 MiB`)
    - `128K` (`131,072` tok): **`3.500 GiB`** (`3,584 MiB`)
    - `262K` (`262,144` tok): **`7.000 GiB`** (`7,168 MiB`)
  - **`35` Local SWA-513 layers** (fixed `1,024`-row ring cap): `35 × 1,024 × 2,048 B =` **`0.068 GiB` (`70.0 MiB` constant!)** (`0.137 GiB` if dual-half mirrored ring).
  - **Workspace & Activations:** `~1.00 GiB` (small `hidden_size = 2048`, `2.5B` active!).

| Exact Real Artifact (`unsloth/flint-v1.1-GGUF @ 3a53d35c54c9`) | Exact Bytes | Decimal GB | Binary GiB | `32K` FP16 KV Total (`+1.94 GiB`) | `128K` FP16 KV Total (`+4.57 GiB`) | `262K` FP16 KV Total (`+8.07 GiB`) | `1× 32 GiB B70` Headroom @ `128K` / `262K` | Fits `1× B70`? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | :---: |
| `flint-v1.1-UD-IQ1_M.gguf` | `11,401,524,992` | `11.40` | `10.618` | `12.56 GiB` | `15.19 GiB` | `18.69 GiB` | `+16.20` / `+12.70 GiB` | YES (multi-slot) |
| `flint-v1.1-UD-IQ2_XXS.gguf` | `11,904,874,240` | `11.90` | `11.087` | `13.03 GiB` | `15.66 GiB` | `19.16 GiB` | `+15.73` / `+12.23 GiB` | YES (multi-slot) |
| `flint-v1.1-UD-Q2_K_XL.gguf` | `13,611,491,072` | `13.61` | `12.677` | `14.62 GiB` | `17.25 GiB` | `20.75 GiB` | `+14.14` / `+10.64 GiB` | YES (multi-slot) |
| `flint-v1.1-UD-IQ3_XXS.gguf` | `14,584,710,912` | `14.58` | `13.583` | `15.53 GiB` | `18.15 GiB` | `21.65 GiB` | `+13.24` / `+9.74 GiB` | YES (multi-slot) |
| **`flint-v1.1-UD-Q3_K_XL.gguf`** | `18,544,260,864` | `18.54` | **`17.271`** | `19.21 GiB` | `21.84 GiB` | **`25.34 GiB`** | **`+9.55` / `+6.05 GiB`** | **YES (full `262K` FP16 KV!)** |
| **`flint-v1.1-UD-Q4_K_XL.gguf`** | `25,105,479,424` | `25.11` | **`23.381`** | **`25.32 GiB`** | **`27.95 GiB`** | `31.45 GiB` *(needs Q8 KV)* | **`+3.44 GiB` @ `128K`** (`-0.06 GiB` @ `262K`) | **YES (`128K` FP16 KV; `262K` w/ `--kv q8_0` `+3.44 GiB`)** |
| `flint-v1.1-UD-Q5_K_XL.gguf` | `29,968,774,912` | `29.97` | `27.911` | `29.85 GiB` | `32.48 GiB` | `35.98 GiB` | `+1.54 GiB` @ `32K` / OOM @ `128K` | `32K` tight only (fits `2× B70`) |
| `flint-v1.1-UD-Q6_K_XL.gguf` | `36,369,282,816` | `36.37` | `33.872` | `35.81 GiB` | `38.44 GiB` | `41.94 GiB` | OOM on `1× B70` | NO (fits `2× B70`) |
| `flint-v1.1-Q8_0.gguf` | `42,350,360,320` | `42.35` | `39.442` | `41.39 GiB` | `44.01 GiB` | `47.51 GiB` | OOM on `1× B70` | NO (fits `2× B70`) |

---

## 4. Honest Stage 1 Verdict & Stage 2 Plan

- **Verdict:** **`STAGE 1 GO` (TOP SINGLE-B70 CODING-AGENT INTAKE CANDIDATE!)**
- **Why GO (and faster to ship than `#647` Cascade-3):**
  1. Clean **`Apache-2.0`** license on both official checkpoint and Unsloth GGUFs.
  2. Verified real **`UD-Q4_K_XL` (`23.381 GiB`)** fits **`1× 32 GiB B70` with `+3.44 GiB` free at `128K` exact FP16 KV** (and `262K` with `--kv q8_0`, or `UD-Q3_K_XL` `17.271 GiB` fits full `262K` FP16 KV with `+6.05 GiB` free).
  3. Only **`2.5B` active params** (`hidden=2048`, `moe_ff=512`, top-`6`) promises very high single-B70 decode tok/s (`~150–220+ tok/s` bandwidth-roofline estimate on `UD-Q4_K_XL`!).
  4. **Zero net-new recurrent kernels** — Stage 2 only needs: (a) per-head `softmax_offset` sink in GQA/FA2, (b) `no_rope_layer_indices` + `513`-tok SWA + `mlp_only_layers=[0,1]` dispatch in a dedicated `flint` graph TU, and (c) Flint XML tool-call dialect parser in `arcane/serve/`.
