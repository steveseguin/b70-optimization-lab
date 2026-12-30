# Stage 1 Intake Screen: Recursive Flint 1.1 (`40B-A2.5B`, `Apache-2.0`) for Single-B70 Coding Agents (`#578`)

- **Date:** 2026-12-30
- **Issue:** `#578` — Strictly zero-download, zero-remote-code Stage 1 metadata, architecture-diff, exact real GGUF artifact-size, and `1× 32 GiB B70` VRAM+KV fit screen for `RecursiveSI/flint-v1.1` + `unsloth/flint-v1.1-GGUF`.
- **Verdict:** **`STAGE 1 GO` (HIGH STRATEGIC VALUE & LOW IMPLEMENTATION EFFORT)** — Clean `Apache-2.0` license, elite single-B70 coding-agent scores (`76.6%` SWE-bench Verified, `91.5%` SWE-bench Pro v2, `64.5%` Terminal-Bench 2.1, only `1.2 pt` 4-bit drop, `≤ 0.4%` tool-call error), real `UD-Q4_K_XL` (`23.381 GiB`) fits `1× B70` at `128K` exact FP16 KV (including the `140 MiB` physical mirrored `2,048`-row SWA ring) with **`+3.37 GiB` free** (`UD-Q3_K_XL` `17.271 GiB` fits full `262K` exact FP16 KV with **`+5.98 GiB` free**), and **zero net-new recurrent kernels are needed** (pure Transformer: GQA `hd=128` + SWA-513/NoPE + learnable `softmax_offset` attention sink + `256`-expert SwiGLU MoE + XML tool parser).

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
| **Learnable attention sink (`softmax_offset`)** | Existing GQA/FA2 online-softmax accumulator (`m`, `l`, `o`) | **Small (~15 LOC):** fold per-head scalar `sink = softmax_offset[h]` as a virtual zero-value entry while rescaling **both** prior denominator `l` and value numerator `o` when `sink > m`: `m_new = max(m, sink); alpha = exp(m - m_new); l_new = l * alpha + exp(sink - m_new); o_new = o * alpha`, then normalize `o_new / l_new` (e.g. `m=0, l=1, o=1, sink=10` → `e^-10 / (1 + e^-10) ≈ 0.0000453979`, not `0.5`!). **Edge cases:** (i) empty valid-score set (`m = -inf, l = 0, o = 0`) with finite `sink` yields `m_new = sink, alpha = 0, l_new = 1, o_new = 0` → **exact `0.0`** (must guard `(-inf) - (-inf)` so `alpha = 0`, not `NaN`); (ii) all-masked with `sink = -inf` or non-finite `sink` (`NaN`/`+Inf`) must fail closed / guard explicitly so `o_new / l_new` never emits `NaN` |
| **`35` SWA-513 (RoPE) + `14` Global (NoPE) layer pattern** | Existing `muse` / `gemma4` mirrored SWA ring + full-attention hybrid dispatch | **Small:** per-layer `use_rope` flag (`false` for `no_rope_layer_indices`) + `1,024`-cap SWA ring (`2,048` physical mirrored rows = `140.0 MiB` if reusing current mirrored ring layout; `513` window) |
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
  - **`35` Local SWA-513 layers** (reusing Arcane's current dual-half mirrored `1,024`-cap ring layout = **`2,048` physical rows/layer**): `35 × 2,048 × 2,048 B =` **`0.137 GiB` (`140.0 MiB` physical)** (an unmirrored `1,024`-row ring would be `70.0 MiB` / `0.068 GiB`, modeled separately; we budget the full **`140.0 MiB` mirrored physical footprint** below!).
  - **Workspace & Activations:** `~1.00 GiB` (small `hidden_size = 2048`, `2.5B` active!).
  - *Note on `--kv q8_0`:* All primary fit numbers below use **exact FP16 KV** (`Lossless`-compatible). Where noted for `UD-Q4_K_XL` at `262K`, `--kv q8_0` is a **separate approximate (non-Lossless) KV mode** that also stores **FP16 Q8 KV scale planes** (`(kv_dim/32) × 2 B = 64 B/tok/plane × 2 × 14 = 1.75 KiB/tok` = `+0.219 GiB` @ `128K`, `+0.438 GiB` @ `262K`, saving `~3.06 GiB` net at `262K` — `43.75%` net reduction vs FP16 KV, not a naive `50%`!) and requires independent Stage 2 quality verification.

| Exact Real Artifact (`unsloth/flint-v1.1-GGUF @ 3a53d35c54c9`) | Exact Bytes | Decimal GB | Binary GiB | `32K` FP16 KV Total (`+2.01 GiB`) | `128K` FP16 KV Total (`+4.64 GiB`) | `262K` FP16 KV Total (`+8.14 GiB`) | `1× 32 GiB B70` Headroom @ `128K` / `262K` | Fits `1× B70`? |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | :---: |
| `flint-v1.1-UD-IQ1_M.gguf` | `11,401,524,992` | `11.40` | `10.618` | `12.63 GiB` | `15.26 GiB` | `18.76 GiB` | `+16.13` / `+12.63 GiB` | YES (multi-slot) |
| `flint-v1.1-UD-IQ2_XXS.gguf` | `11,904,874,240` | `11.90` | `11.087` | `13.10 GiB` | `15.72 GiB` | `19.22 GiB` | `+15.67` / `+12.17 GiB` | YES (multi-slot) |
| `flint-v1.1-UD-Q2_K_XL.gguf` | `13,611,491,072` | `13.61` | `12.677` | `14.69 GiB` | `17.31 GiB` | `20.81 GiB` | `+14.08` / `+10.58 GiB` | YES (multi-slot) |
| `flint-v1.1-UD-IQ3_XXS.gguf` | `14,584,710,912` | `14.58` | `13.583` | `15.59 GiB` | `18.22 GiB` | `21.72 GiB` | `+13.17` / `+9.67 GiB` | YES (multi-slot) |
| **`flint-v1.1-UD-Q3_K_XL.gguf`** | `18,544,260,864` | `18.54` | **`17.271`** | `19.28 GiB` | `21.91 GiB` | **`25.41 GiB`** | **`+9.48` / `+5.98 GiB`** | **YES (full `262K` exact FP16 KV!)** |
| **`flint-v1.1-UD-Q4_K_XL.gguf`** | `25,105,479,424` | `25.11` | **`23.381`** | **`25.39 GiB`** | **`28.02 GiB`** | `31.52 GiB` *(exceeds FP16 KV by `0.13 GiB`)* | **`+3.37 GiB` @ `128K`** (`-0.13 GiB` @ `262K`) | **YES (`128K` exact FP16 KV; `262K` only in separate approximate `--kv q8_0` mode)** |
| `flint-v1.1-UD-Q5_K_XL.gguf` | `29,968,774,912` | `29.97` | `27.911` | `29.92 GiB` | `32.55 GiB` | `36.05 GiB` | `+1.47 GiB` @ `32K` / OOM @ `128K` | `32K` tight only (fits `2× B70`) |
| `flint-v1.1-UD-Q6_K_XL.gguf` | `36,369,282,816` | `36.37` | `33.872` | `35.88 GiB` | `38.51 GiB` | `42.01 GiB` | OOM on `1× B70` | NO (fits `2× B70`) |
| `flint-v1.1-Q8_0.gguf` | `42,350,360,320` | `42.35` | `39.442` | `41.45 GiB` | `44.08 GiB` | `47.58 GiB` | OOM on `1× B70` | NO (fits `2× B70`) |

---

## 4. Honest Stage 1 Verdict & Stage 2 Plan

- **Verdict:** **`STAGE 1 GO` (TOP SINGLE-B70 CODING-AGENT INTAKE CANDIDATE!)**
- **Why GO (and faster to ship than `#647` Cascade-3):**
  1. Clean **`Apache-2.0`** license on both official checkpoint and Unsloth GGUFs.
  2. Verified real **`UD-Q4_K_XL` (`23.381 GiB`)** fits **`1× 32 GiB B70` with `+3.37 GiB` free at `128K` exact FP16 KV** (including the `140.0 MiB` physical mirrored SWA ring; `262K` fits only in separate approximate `--kv q8_0` mode, or `UD-Q3_K_XL` `17.271 GiB` fits full `262K` exact FP16 KV with `+5.98 GiB` free).
  3. Only **`2.5B` active params** (`hidden=2048`, `moe_ff=512`, top-`6`) promises very high single-B70 decode tok/s (`~150–220+ tok/s` bandwidth-roofline estimate on `UD-Q4_K_XL`!).
  4. **Zero net-new recurrent kernels** — Stage 2 only needs: (a) per-head `softmax_offset` sink in GQA/FA2 with full `(m, l, o)` rescaling, (b) `no_rope_layer_indices` + `513`-tok SWA (`2,048`-row mirrored ring) + `mlp_only_layers=[0,1]` dispatch in a dedicated `flint` graph TU, and (c) Flint XML tool-call dialect parser in `arcane/serve/`.
