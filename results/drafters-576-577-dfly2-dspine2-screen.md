# Stage 1 Drafter Intake Screen: `DFly2-B6` (`#576`) & `DSpine2-b8` (`#577`)

- **Date:** 2026-12-30
- **Issues:**
  - `#576`: `AngelSlim/DS-V4.1-Flash-DFly2-B6` (`Apache-2.0`, 3-layer KV/index-sharing block-6 drafter for `DeepSeek-V4.1-Flash`)
  - `#577`: `tencent/Qwen4-35B-A3B-DSpine2-b8` (`Apache-2.0`, 5-layer QSA+GDN+Token-Spine block-8 drafter for `Qwen4-35B-A3B`)
- **Method:** Strictly zero-download Hugging Face metadata inspection (`config.json`, `README.md`, pinned SHAs & exact safetensors byte sizes) compared honestly against Arcane's **currently shipped** DeepSeek-V4.1 `DSpark k=5` (`134.42 tok/s`, `85.5%` accept, `4.85 tok/step` live on TurinD8 `6× B70`) and Qwen4 MTP / DFlash-2 lanes. Zero weights downloaded; zero remote code executed.
- **Verdicts:**
  - **`#576` (`DFly2-B6` for DeepSeek-V4.1):** **`STAGE 1 DEFER`**
  - **`#577` (`DSpine2-b8` for Qwen4-35B-A3B):** **`STAGE 1 CONDITIONAL GO / DEFER (LONG-CONTEXT TRACK)`**

---

## 1. Pinned Artifacts & Exact Specifications

| Field | `#576` `AngelSlim/DS-V4.1-Flash-DFly2-B6` | `#577` `tencent/Qwen4-35B-A3B-DSpine2-b8` |
| --- | --- | --- |
| **Pinned HF Commit** | `018ab15e33c6af2a458f3a2bca25872e9ceb7e5a` | `a548885901d0483d8ccf015593de2b10b2169a0d` |
| **License** | **`Apache-2.0`** (clean OSI) | **`Apache-2.0`** (clean OSI) |
| **Target Model** | `deepseek-ai/DeepSeek-V4.1-Flash` | `Qwen/Qwen4-35B-A3B` |
| **Exact Weight Size** | **`8,847,525,344 B` = `8.240 GiB`** (`4` shards: `FP8` block-32×32 `ue8m0` + `FP4` experts + BF16 shared experts) | **`1,122,088,024 B` = `1.045 GiB`** (`1` `model.safetensors`, BF16/FP8 `use_fp8_weights: true`) |
| **Draft Architecture** | **`3` full MoE+DSA draft layers** (`layers 40, 41, 42`, `384E` top-`6`, `hidden=5120`, `moe_ff=2304`, `1` shared expert); `block_size = 6` (`5` drafts) | **`5` dense layers** (`hidden=2048`, `ff=6144`, `16Q/2KV`, `hd=256`); `block_size = 8` (`7` drafts), `mask_token_id = 248077` |
| **Private Drafter KV / Indexer** | **`0 B` private KV**, **`0` drafter indexer** (reads target DSA KV + target indexer top-`k` positions directly!) | **`0 B` private KV** (`zero_draft_kv: true`; reads target QSA layers `[23,27,31,35,39]` `k_sel=2048, w_loc=512` + advances target GDN states on layers `34, 38`!) |
| **Special Subsystems** | Target-paired DSA KV sharing + target top-`k` index sharing (`0.873–0.880` mass overlap) | `qsa_use_qo_adapter`, `clsm_gdn` (`readonly` + `inblock_wy`), `qsp_bridge` Token Spine (`core_k=8192, top_m=16, rank=384, spine=512` @ layers `3,4`), `causal_dual` tail (`ff=4096`) |
| **Published Performance** | vLLM support *"in progress"*; saves `3.4 KiB/tok` private KV (`1.73×` concurrency @ `32K`) | **`4.74` mean accepted length** across 8 benchmarks (eliminates `> 2K` SWA decay); up to `3.15×` speedup in SGLang |

---

## 2. Honest Comparison vs Arcane's Shipped Lanes

### A. `#576` `DFly2-B6` vs Shipped DeepSeek-V4.1 `DSpark k=5` (`6× B70`)

| Metric | Shipped Arcane `DSpark k=5` (TurinD8 Live) | `DFly2-B6` (`#576`) | Delta / Risk |
| --- | --- | --- | --- |
| **Live Throughput / Accept** | **`134.42 tok/s` · `85.5%` accept · `4.85 tok/step`** | Unmeasured on B70; `block_size=6` caps max possible at `6.0 tok/step` | **Very narrow ceiling (`≤ +0.5–1.0 tok/step` max)** over an already-exceptional `85.5%` baseline! |
| **Drafter Weight VRAM** | **`3.86 GiB`** (qualified MRE `#521`) / `7.92 GiB` MXFP4 | **`8.240 GiB`** FP8/FP4 (`2.13×` larger than MRE!) | On `6× B70` (`r5` has only `2.90 GiB` free @ `256K`), adds `+1.37 GiB/rank` sharded (or OOMs unsharded) |
| **Private Drafter KV** | `0 B` in Markov/MRE (`DSpark` has no full-context KV bloat) | `0 B` (shares target DSA KV + index) | Tie on KV capacity |
| **Loader & Kernel Effort** | Already shipped, verified, and tuned | **High:** 3 full `384E` MoE+DSA draft layers + cross-rank target DSA KV/index sharing across `6× B70` block owners + `ue8m0` FP8/FP4 draft loader | Heavy engineering & cross-rank sync overhead for minimal ceiling gain |

### B. `#577` `DSpine2-b8` vs Shipped Qwen4 `MTP` & `DFlash-2`

| Metric | Shipped Arcane Qwen4 `MTP` (`blk.40`) / `DFlash-2` | `DSpine2-b8` (`#577`) | Delta / Risk |
| --- | --- | --- | --- |
| **Weight VRAM** | `~0.5–1.1 GiB` | **`1.045 GiB`** BF16/FP8 (`~0.55 GiB` in Q4) | Compact; easy `1× B70` fit |
| **Private Drafter KV** | `DFlash-2`: fixed `2048`-tok SWA ring (`~40 MiB`); `MTP`: 1 full layer (`2 KiB/tok` = `256 MiB` @ `128K`) | **`0 B` private KV** (`zero_draft_kv: true`) | Saves `100%` of drafter KV + solves `> 2K` SWA decay |
| **Long-Context Acceptance** | `DFlash-2` SWA window decays past `2K`; `MTP` capped at `MAX_DRAFT=3..4` | **`4.74` mean accepted length** across long contexts (`block_size=8`) | Genuine algorithmic advantage at `> 8K–128K` context! |
| **Loader & Kernel Effort** | Already shipped & verified | **High (4 net-new coupled subsystems):** target-QSA direct read + `qo_adapter`, `clsm_gdn` (`readonly` + `inblock_wy`), `qsp_bridge` Token Spine (`8192`-core lexical expectation), and `causal_dual` tail | Non-trivial engineering surface inside `qwen4_graph.hpp` |

---

## 3. Honest Stage 1 Verdicts

- **`#576` (`AngelSlim/DS-V4.1-Flash-DFly2-B6`):** **`STAGE 1 DEFER`** — Clean `Apache-2.0` license, but our shipped `DSpark k=5` (`3.86 GiB` MRE, **`134.42 tok/s` / `85.5%` accept / `4.85 tok/step`**) already sits near the `block_size=6` ceiling; paying `8.24 GiB` + 3 full MoE/DSA draft layers across `6× B70` block owners has poor ROI.
- **`#577` (`tencent/Qwen4-35B-A3B-DSpine2-b8`):** **`STAGE 1 CONDITIONAL GO / DEFER (LONG-CONTEXT TRACK)`** — Clean `Apache-2.0`, compact `1.045 GiB`, `0 B` private KV, and genuine `4.74` accepted-length upside past `2K` context, **but** requires 4 net-new coupled subsystems (`QSA read`, `inblock_wy GDN`, `Token Spine`, `causal_dual` tail). Defer behind lower-effort / higher-ROI tracks (`#578` Flint 1.1, `#589` TP fences, `#132` suffix ranker, `#244`/`#219` VMM fixes) and revisit when long-context Qwen4 acceptance becomes the primary bottleneck.
