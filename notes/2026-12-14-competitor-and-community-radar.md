# Competitor, Ecosystem & Driver Radar (2026-12-14)

Read-only GitHub API, release-note, and upstream compiler/runtime scan conducted on **2026-12-14** across the active repositories tracked in [the source registry](../suggestions/findings/sources.md). No outside repositories were cloned or executed.

## 1. Upstream Driver & Toolchain Check (`compute-runtime` / `IGC`)

- **Latest official releases remain `NEO 26.44.40734.8` and `IGC v2.43.9`**, matching Arcane's staged `/mnt/fast-ai/neo-26.44` AOT toolchain (`B70_USE_NEO2644_OCLOC=1`). No newer tagged upstream NEO or IGC release has shipped since Wave-8P.
- **Notable upstream commits landed Dec 14 on `intel/compute-runtime` (`main`):**
  - `e3605c25`: `performance: make LEO kernel arg-set check O(1) and store image args in vector` (reduces per-launch host overhead on heavy-launch sublayers).
  - `130a1d53`: `fix: request coherent PAT for uncached multi handle imports` (worth re-testing P2P IPC handles when NEO `26.48+` is tagged).
- **Notable upstream commits on `intel/intel-graphics-compiler` (`main`):**
  - `fa19a98c` (`Promote every instruction in PromoteSubByte`), `798f1e22` (`Emit uniform switches as switchjmp jump tables`), and `bc1b275f` (`Remove noInf fast-math flag on clamp`). Keep an eye on `Promotion` & `clamp` interactions when upgrading beyond IGC `v2.43.9`.

## 2. Native Xe2 / Battlemage Inference Engines

### `SergiioB/xe-serve` (`v0.15.0-rc.4`, released 2026-12-14)
- **Where Arcane already leads:** On `DeepSeek-V4.1-Flash` (`6× B70 EP=6` vs `xe-serve`'s `2× B70` host-RAM offload `2.25bpw EXL3`), Arcane's all-VRAM `6× EP=6` runs `667.9 tok/s` prefill and `75.1 tok/s` Balanced (`53.4 tok/s` Lossless code) vs `xe-serve` reporting `96.0–271.0 tok/s` prefill and `8.05–15.7 tok/s` decode.
- **Actionable ideas worth evaluating for Arcane backlog:**
  1. **BF16 XMX Indexer & Linear Prefill (`32fd12f5`):** `dsv41_bf16_linear_xmx`, `dsv41_indexer_score_xmx`, and `dsv41_sparse_attn_xmx` kept `0 B` spill in `v0.15.0-rc.4`. Matches Arcane's planned Wave-20M upgrade to replace `MatmulF32SlmExactKernel` on DeepSeek-V4.1's BF16-stored `idx_q_b` / `idx_proj` / `comp_kv` / `comp_gate` tensors.
  2. **`XeBit4.2` mixed-precision tier (`PR #144`, `120a8fae`):** Quantizes Qwen4 dense attention/GDN/`shared_expert.{gate,up}` to 4-bit while keeping only `shared_expert.down_proj` and `lm_head` in INT8 (`~3.8 GiB` VRAM saved vs full INT8 dense `XeBit4.9`). Useful if targeting `24 GB` Arc GPUs or massive KV concurrency without moving all dense projections back to Q4 GGUF.
  3. **`65K`-vocab MTP shortlist (`PR #154`) & QSA-boundary guard (`PR #152`):** Worth checking on Qwen4 MTP / Glimpse-style boundary safety and memory footprint.
  4. **Explicit `-rc` checkpoint gate (`d56ad14d`, `c137e49d`):** Confirmed **no `mul1` EXL3 checkpoint exists on HF for `DeepSeek-V4.1-Flash-1214` yet** — reinforcing our choice to stage `AtomicChat/DeepSeek-V4.1-Flash-1214-GSQ-RCO-GGUF` cleanly.

### `avra-m3/c0ven` (`PR #265–#277`, merged 2026-12-14)
- **Bit-exact Qwen4 / 3.8 Flash-Next prompt attention optimization (`#266`, `#269`, `#271`):**
  - Moving `Q` from registers into per-subgroup SLM eliminated `2,048 B` register spill + `8,192 B` private memory at `256 GRF` (`#266`/`#271`, `-40–50%` attention step latency), and issuing `4`-ahead batched K reads (`#269`) cut another `10–25%` off attention (`~7.5%` combined 255K TTFT, bit-exact).
  - *Actionable backlog check:* Audit Arcane's `qwen4_graph.hpp` / `xe2_qsa_attention` & `qwen35_graph.hpp` attention kernels at `M >= 128` for `Q`-in-SLM + `4`-ahead K read batching (especially 128K–262K QSA long prompts).
- **Chunked FP16 XMX WY GDN prefill (`#265`, `#268`, `#272`, `#273`, `#275`, `#276`):**
  - `p_gdn_conv_norm_f16` + `p_gdn_wy_prep` (FP32/TF32 `T_inv`) + `p_gdn_state_recur` + `p_gdn_intra_out` for `qwen4exp`. Good cross-check for Arcane's `xe2_gdn_xmx.hpp` (`Wave-8L`) whenever revisiting Qwen4 / Qwen3.5 chunked prefill.
- **Tooling note (`#270`):** `--claim prompt --rounding` checks post-prefill continuation KL (not just `prompt=0`), catching prefill-only precision regressions cleanly.

### `Niluthon/Xenithium` (`58d83c27`) & `nxtlvlyt/b-line` (`v1.0.0`, 2026-12-14)
- **`Xenithium` (`17eaeff1`, `a7246ee6`):** Propagates client disconnect / request deadline cancellation immediately to abort in-flight queued media preprocessing. Worth adopting in `arcane/serve/universal_server.py` (alongside `#426` Social Stream Ninja interruptible voice turns) so canceled image/audio work never clogs helpers.
- **`Xenithium` (`e88646be`):** Added Arc Pro B50 (`bmg-g21` 16 GB) support (aligns with Arcane's `#385` / G21 AOT expansion).

## 3. Upstream Kernels, Multi-Repo Patterns & Technique Encyclopedia

- **`ashhart/TensorFold` (`7c9fb4f1`, Dec 14):** `tfq6` batched MoE kernels quantize `X` once per projection and pipeline next-block loads — identical principle to Arcane's planned Wave-20M `(FP16 X, FP32 sx)` shared prepack across all 8 `Q5_K` projections in `DeepSeek-V4.1-Flash-1214`.
- **`vllm-project/vllm-xpu-kernels` (`a1dcef5a`, `#771`, Dec 14):** Replaced warp-parallel reduction with scalar accumulator in small-batch `moe_align_block_size` prefix sum to shave launch/barrier overhead when active hits per expert are tiny.
- **`lxe/inference-optimization` (`7ca7648e`, Dec 12):** Added `three-stream-expert-prefill-exchange.md`, `expanded-image-prefix-cache-keys.md`, `hyper-connection-fusion.md`, and `indexer-block-scorer-queries-in-registers.md`. Directly reinforces Arcane's Wave-20M HC fusion + BF16 indexer + EP overlap priorities and `image_hash` prefix-cache keying.
