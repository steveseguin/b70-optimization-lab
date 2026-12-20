# Muse Glimmer 1.5 in Arcane: integration design (read-only research, no files edited)

Paths below are relative to `arcane/` unless noted.

## 0. Facts I checked that change the brief
- **Muse RoPE is NORM (interleaved pairs), not NeoX.** llama.cpp `src/llama-model.cpp:~3702` returns `LLAMA_ROPE_TYPE_NORM`, and `rope_pattern = is_swa_impl` means only local layers get RoPE. Pass `neox=false`. The Gemma SWA rope table is NeoX-only (`gemma4_swa_rope_table.hpp:86`), so it can't be reused as is.
- **The drafter GGUF has extra metadata:** `tokenizer.ggml.mask_token_id = 201818`, `eot = 200008`, `add_bos_token = True`, NeoX RoPE (`llama-model.cpp:3824`), eps 1e-5. `blk.*.attn_conv_base` is **F32 [6656,2,2]**, not BF16. There is no post-norm, no token_embd and no output tensor (it borrows the target's), and no logit_scale/softcap key. So llama.cpp gives the selector **raw** lm_head logits (`dflash.cpp:1180-1190`). The drafter embedding is a raw `get_rows(tok_embd)` with **no** norm (`dflash.cpp:1059`).
- **Taps are the residual stream *entering* layers 2/14/26/38/50.** `res->t_layer_inp[il] = inpL` in `muse-glimmer.cpp`. FCAT = 5·6656 = 33280, which matches `fc`.
- **Muse and Inkling-2 vocabularies are completely different** (199,989 of the first 200k ids differ; I compared both GGUFs). So `share/dsp-vocab-freq.txt` **cannot** be reused.
- **The chat template is a new "ATEM" dialect** (`<|start|>…<|message|>…<|eot|>`, `reasoning_effort` low/medium/high/xhigh → 8/32/256/512, `<|patch|>`/`<|video|>` placeholders). It is not the Inkling template.
- **The gate multiplies elementwise** (4096 values per token, sigmoid of `attn_gate @ attn_norm(x)`). Image embeddings also go through the unweighted embedding RMS norm, because llama.cpp's `build_inp_embd` feeds both paths.
- Weight sizes: one layer is 483.9M Q4_K elements ≈ 272.2 MB, so 52 layers ≈ 14.155 GB. token_embd and output are 0.757 GB each. Total ≈ 15.67 GB, which matches the file.

## 1. Recommendation: new `MuseGlimmerGraph` in a new `src/models/muse_tu.cpp`
**Don't extend Gemma4Graph.** It is 3201 lines with PLE, shared-KV, MoE, V-norm, scale 1.0, GeGLU and proportional global RoPE, all in its hot `layer_tile` (`gemma4_graph.hpp:2776-2960`). Muse would add a gate, NoPE globals, SwiGLU, a weightless embedding norm, logit_scale and eps 1e-8 post-norms. That is more branches in a lossless-receipted hot loop, plus a rebuild of Gemma for every Muse edit.

**Don't extend DenseGraph either.** It has no sandwich norms, SWA or softcap (`dense_graph.hpp:1144-1250`).

**Use a new TU.**
- `other_models_tu.o` is already 27 MB. `build.sh:128` budgets about 5 GiB per heavy icpx job on the 15 GiB host, and `-fsycl-device-code-split=per_source` gives Muse its own device image.
- Incremental Muse edits then rebuild only `muse_tu.o`.
- Cost: the Q4_K launch_gemm and attention templates get instantiated a second time, roughly +15–25 MB of binary.
- Files to add:
  - `src/models/muse_glimmer_graph.hpp` (~1.5–1.8k lines)
  - `muse_dflash2.hpp`
  - `muse_vision.hpp`
  - `muse_tu.cpp` (~150 lines)
- Register the TU in `scripts/build.sh:226-232` TUS and `scripts/build_dev.sh:51-57` SRCS. Declare `make_muse_glimmer_graph(gguf, cards, ctx, q8_kv, slots)` in `model_factories.hpp`.

**What the new graph reuses as-is (header-only, no class coupling):**
- `DenseTpLayout` / `compute_tp_layout` (`dense_graph.hpp:32-58`).
- `b70::gemma4_ring` (`gemma4_swa_kv_ring.hpp`: `ring_cap` :49, `decide` :145, `translate` :181, `launch_mirror` :232).
- `gemma4_softcap_argmax.hpp:160`.
- `launch_gemma4_ple_post_norm_add_scale` (`gemma4_ple_ops.hpp:132`; fused rms+residual with an eps parameter).
- `gemma4_qkv_can_reuse_q4k_split` / `launch_gemma4_q4k_m256_xmx_prepared_typed` (`gemma4_admission.hpp:58,115`).
- The FUSE_GU dispatch-class rule (`gemma4_graph.hpp:2203-2212`).
- `hc_glue`, `TPAllReduce`, `model_sampling`.

## 2. Kernels and helpers to reuse
| Need | Reuse |
|---|---|
| Q4_K decode, M=1 | `b70::launch_gemm` (`include/kernels/dpas/xe2_gemv.hpp:9640`) → `dispatch_m` (:9846) → `dispatch_gemv_mr<GGML_Q4_K,1>` (:2070). That runs `GemvMRKernel` (:657) with R=2 when N≥4096, else R=1. Do **not** repack to Q4_K_P until it is A/B'd (`repack_kquant_dev_weight` :241, `allow_q4k`). |
| Verify M=2..8, lossless | Wrap the verify forward in `b70::VerifyScope` (`include/runtime/dispatch_m.hpp:120`). `dispatch_m(M)` then returns 1, and `verify_chunk_cap(…, kVerifyChunkMax=8)` (:66) keeps every row on the M=1 SIMT family. `GemvMRKernel` per-row math does not depend on M or R (comment at :2081-2088). |
| Verify M=9..16 | `kVerifyChunkMax=8` is referenced in **94 places**, so don't raise it globally. Stage 2: run the 16-row verify as two 8-row chunks. Optional: a Muse-local call to `dispatch_gemv_mr<GGML_Q4_K,16>` (already instantiated for prefill, :9867) after a 0-ULP proof that MR16 equals MR1. Its SIMT compute (~848 GFLOP/step) makes it no faster than two chunks. See the Stage 3 DPAS item. |
| Q4_K prefill (XMX) | `launch_gemm` with M≥8 → `dispatch_xmx_wide<GGML_Q4_K>` (:9817-9818) → `launch_gemm_xmx_dpas` (:5240, exact-split `launch_xmx_split_x` :2773). At M=256, q/gate/k/v share one split through `launch_gemma4_q4k_m256_xmx_prepared_typed`. |
| Q+gate (+K+V), gate+up stacking | Stack Q and gate (N 4096+4096, both N≥4096 so R=2, same family) and gate+up [39936×6656] as one launch each. `launch_swiglu(…, fused=true)` (`norm_hc/xe2_ops.hpp:3093`) as in `dense_graph.hpp:1242`. Gate the stacking on a 0-ULP test like Gemma's FUSE_GU. |
| RMSNorm variants | `launch_rmsnorm(q,x,w,out,M,D,eps)` (`xe2_ops.hpp:597`); `weight=nullptr` gives the unweighted embedding norm (eps 1e-5, in-place safe). Post norms: `launch_gemma4_ple_post_norm_add_scale(q, x, out, w, nullptr, M, E, 1e-8f)`. |
| q/k norm + RoPE | `launch_head_rmsnorm` (:636) on q (32 heads) and k (2 heads). `launch_rope(q,buf,M,H,128,128,pos0,500000.f,/*neox*/false)` (:673), **local layers only**; skip it on globals. Wide path: `launch_rope_wide` (:719). |
| Attention, GQA 16:1, HD 128 | `launch_gqa_attn_impl<false>(…, scale=1/sqrt(128), swa_window = local ? 2048 : 0)` (:2675). Prefill M≥32 goes to `launch_gqa_fa_xmx_ext_if_applicable` (HD128, gqa%2, SWA OK). Decode/verify goes to `launch_gqa_splitk_if_applicable` (`attention/xe2_gqa_splitk.hpp:423`); splits depend only on row_len, so it is M-invariant. **It rejects M>8 (:431).** For M=9..16, call it in ≤8-row slices with advanced `pos0`, which keeps it 0-ULP. KV writes: `launch_kv_write_f16` (:785). Local layers: Gemma ring (`translate`, `launch_mirror`, poison test). |
| Sigmoid gate | `launch_mul_sigmoid_gate(q, d_attn, d_gate, M*4096)` (`xe2_ops.hpp:3245`), applied before `wo`. A fused gate+wo epilogue is optional later. |
| Embedding | `launch_embed_lookup` (`xe2_gemv.hpp:15822`; Q4_K branch :15764), then unweighted rmsnorm. Keep token_embd **un-repacked**. |
| Logit scale + softcap + argmax | `launch_gemma4_softcap_argmax` (`gemma4_softcap_argmax.hpp:160`) plus a new `float pre_scale=1.0f` parameter. x·1.0f is exact in IEEE, so Gemma's bits are unchanged. Sampling path: scale+softcap kernel, then the sampler. Batched verify: same kernel with B=M. |
| TP 2/4 | `compute_tp_layout(32,2,128,tp)`: TP2 gives kv_local 1; TP4 gives kv_rep 2. Q/gate/K/V use `upload_weight_row_slice` (`runtime/device.hpp:657`); wo/down use `upload_weight_col_slice` (:750). Allreduce follows the Gemma pattern (`gemma4_graph.hpp:2709-2719`). The vocab-sharded head follows Gemma `lm_shard` (:615); 202048/4 = 50512. |

## 3. Gaps (new code, rough sizes)
1. **Graph + TU:** `muse_glimmer_graph.hpp` ~1.6k lines, `muse_tu.cpp` ~150.
2. **Config parsing.** `gguf.hpp` doesn't parse `logit_scale` (+5 lines near :2561). `layer_is_swa` (:2571) and `rope_theta_swa` already parse. Muse must stay **out** of the `rope_neox` list (:2551).
3. **Dispatch** (~60 lines):
   - `src/engine.hpp:251-266`: `else if (cfg.arch=="muse-glimmer")`.
   - `tools/b70_engine.cpp`: `--vision` allow list :2121-2129, handoff env :2426, `--spec` 1..15 for this arch, prompt-lookup list :1939.
4. **TP4 uneven FFN split.** ff_local = 4992 isn't a multiple of 256, so `upload_weight_col_slice` would throw at :758. Use 20/20/19/19 superblocks (5120/5120/4864/4864), with per-rank `ff_local` in the graph (~80 lines).
5. **Softcap pre-scale** (+20 lines) and a 16-row-chunked attention wrapper (~20).
6. **Tokenizer** (`include/loaders/tokenizer.hpp`, ~300–400 lines + Jinja parity test):
   - The pre-tokenizer already works (`uses_gpt4o_pre` :588).
   - Add `is_muse_arch()`, `muse_chat_segments` (ATEM roles + effort), add_bos.
   - Stop ids `<|eot|>` 200008, `<|eom|>`, `<|end_of_text|>` 200001 (`default_stop_ids` :546-562).
   - Serve side: an ATEM tool dialect plus `_wrap_vision_ids` in `serve/universal_server.py` (~300 lines Python).
7. **Catalog** (`cli/b70_cli/catalog.py`):
   - Tier-1 entry near :378.
   - Add `muse-glimmer` to `B70_UNIVERSAL_ARCHS` / `B70_UNIVERSAL_TP_ARCHS` (:72-75) and `ARCANE_GATED_ARCHS` (:47).
   - Drafter sidecar match on `dflash-<stem>` (~50 lines).
8. **Stage 3 perf kernel: a row-invariant Q4_K DPAS family used for both M=1 and M≤16** (the same idea as Inkling's `compact_rows`, `quant/xe2_inkling_ops.hpp:2105`, which is Q8_0/Q6_K/BF16 only, m≤8, fixed widths). Integer codes go through DPAS against 3-part BF16 activation splits, with d·sc and dmin·m applied per 32-element sub-block. ~600–900 lines plus a 0-ULP harness. Without it, a 16-row verify is SIMT compute-bound.
   - `dpas/xe2_dense_kquant_iq4xs_dpas_m8.hpp` (Q4_K, M≤8, but FP16 activations and an RC4/RC8 split) is a starting point for speed mode only.

## 4. DFlash-2 drafter
**Use compile-time geometry, not runtime parameters.** The kernels depend on constexpr shapes:
- `static_assert(R==SCORE_R_TILE && E%NORM_WG==0 && TOPK==SG)`, `inkling2_dflash2.hpp:63`.
- Register arrays sized E/NORM_WG in `EmbedNormK`/`RmsNormK`.
- Fixed `h_cand`/`h_scores` sizes.

**Refactor plan:**
- Move the geometry-agnostic parts of `inkling2_dflash2.hpp` into `src/models/dflash2_core.hpp`, templated on a `Geo` traits struct. Parts to move:
  - `Cand`/`sg_sort16`/`sg_merge16`, `TopK1K/2K`, `ScoreK`, `walk_lattice`.
  - `ConvK`, `ConvResNormK`, `QkNormRopeK`, `CtxKvK`, `SiluMulK`, `RmsNormK`.
  - The shortlist/dirty-tile logic.
- `Geo` contents: E, F, HQ, HKV, HD, B, NL, NTAPS, WIN, RING, VOCAB, MASK_ID, THETA, EPS, NEOX, SOFTCAP, weight/selector types.
- Inkling keeps `using InkGeo = Geo<2304,6912,32,8,128,8,5,4,…>` and its own Q8/Q6 projection backend (compact_rows, Q4GemmK). Its bits are unchanged; prove that with existing receipts.
- Muse adapter `muse_dflash2.hpp`: `Geo<6656,19968,32,8,128,16,5,5, WIN 2048, RING 4096, VOCAB 202048, MASK 201818, THETA 5e5, EPS 1e-5, NEOX, no softcap/scale>`.
  - Checks: G=4 is the same as Inkling; NGROUPS = 416 and CPROJ = 1664 match the tensors; E%256 = 0 holds.

**Muse backend:**
- All Q4_K projections (fc K=33280, q/k/v/o, gate/up/down) go through `b70::launch_gemm`. M=16 takes the XMX path. Context injections of any M use XMX/GemvMR. Run inside `DrafterScope`; draft arithmetic only changes acceptance.
- BF16 `conv_proj` and `selector_hidden` also go through `launch_gemm` (BF16).
- New `ScoreK` variant reading BF16 `selector_predecessor`/`successor` (`bf16_at` instead of `q8_at`; ~15 lines).
- Embedding is a raw Q4_K `launch_embed_lookup` (no norm).
- **Head:** gather the shortlist's raw Q4_K rows (3744 B per row) from the target `output.weight` into a compact matrix (~40-line kernel replacing `GatherCompactQ6K`), then `launch_gemm` Q4_K.
- `df2_attn::launch<4,false>` (`attention/xe2_df2_attn.hpp:395`) takes runtime rows. B·G = 64 is fine, but `SLOTS_MAX=8` (:46) is documentation only, so re-check `nrh=8` in a Card-5 test.
- **New data:** a Muse frequency list `share/muse15-vocab-freq.txt` from an offline corpus tokenization (~100-line script). The tail is the specials 200000..202047.
- Size: core move ~700 lines, Muse adapter ~600, Inkling shim ~100.

**What the target must expose:**
- Tap capture into `float taps[M][5][6656]` on rank 0 when `il ∈ {2,14,26,38,50}`. Copy `d_x` at the **start** of the layer, mirroring `inkling2_graph.hpp:2545` and `TapCopy` :1727.
- `inject(taps, pos0, n, skip)` after prefill chunks and accepted verify rows. Optionally a 2047-row tap ring for prefix restore (~272 MB).
- `decode_step_mtp` (pattern at `inkling2_graph.hpp:3859`): draft k≤15 → verify M=k+1 under `VerifyScope` → batched softcap-argmax → commit the accepted prefix. Rejected KV rows are simply overwritten later; local ring rows need the mirror.
- Spec defaults: k≤7 (one 8-row verify) in Stage 2; k=15 once the Stage-3 DPAS family lands.

## 5. Vision
**Closest base is `qwen35_vision.hpp`.** It already has two temporal patch-conv slices summed at load (Muse has `v.patch_embd.weight` and `.weight.1`), a learned position table with bilinear interpolation, LayerNorm with bias, q/k/v/o biases, 2D vision RoPE and a 2×2 merge. It runs on `vit_xe2` (`dpas/xe2_vit_ops.hpp`). `inkling2_vision` and `lfm3_vision` are farther away; `gemma4_vision` is a different layout.

**Gaps (~1.0–1.2k lines in `muse_vision.hpp`):**
- `FullAttention<HD>` only allows HD 64 or 72 (`xe2_vit_ops.hpp:267`). Muse needs **HD 96** (1536/16), about 100 lines.
- Block-diagonal 32×32-patch windows on sparse layers; every 4th and the last layer are global. Apply `sp_perm` once after the position embedding, then run `FullAttention` per window segment; inverse-permute after `post_ln`.
- RoPE base 10000: the first half of head_dim rotates by width position, the second by height, positions 1-indexed.
- `vit_xe2::matmul` takes only F32/F16/BF16 (:484). Muse weights are **Q4_1/Q8_0**, and neither is exact in BF16/FP16, while F32 would be about 7 GB. Add Q4_1/Q8_0 decoders in the matmul (~150 lines).
- Exact-erf GELU; pixel-shuffle `ds_perm` into 6144-wide rows; 3-layer BF16 MLP (6144→4096→4096→6656, no biases, GELU-erf between).
- Port `muse_glimmer_grid_size` (`tools/mtmd/mtmd-image.cpp:2052`). Mean and std are 0.5; resize is a plain stretch with no padding.
- Check `resize_position_embeddings` corner semantics against Qwen's aligned-corners interpolation.
- Framing: `<|image_start|>` + rows + `<|image_end|>`. Rows: 896² → 4096 patches → 1024 output rows (cap 4096 output rows per image).
- Wire through the factory env `B70_MUSE_VISION_PATH`. VRAM ≈ 1.6 GiB weights + ~0.6 GiB activations.

## 6. Memory fit (FP16 KV)
- **Per layer:** 2 KV heads × 128 × (K+V) × 2 B = **1,024 B/token**.
- **Global (13 layers): 13,312 B/token.**
- **Local (39 layers):** plain 2048-row window = 78 MiB fixed. With the Gemma mirrored ring, cap = next_pow2(2304) = 4096, so 2·cap = 8192 rows × 1 KiB × 39 = **312 MiB fixed** (`ring_max_m` = 2049, so prefill chunks fit). Without a ring, local layers would cost 39,936 B/token.
- **1× B70**, assuming ~31 GiB allocatable (confirm with `total_mem()`):

| Item | GiB |
|---|---|
| Target | 14.60 |
| Drafter | 1.75 |
| Drafter KV (5 × 4096 × 4 KiB) | 0.08 |
| Tap ring | 0.25 |
| Local ring | 0.30 |
| Scratch | ~1.0 |
| Reserve | 1.0 |
| **Total fixed** | **~19.0** |

  - That leaves ~12 GiB, or **~0.96M tokens** of global KV.
  - Without the drafter, it exceeds the model's 1,048,576 max.
  - With vision, about 0.78M.
  - Suggested default `--ctx 262144` (3.25 GiB KV).
- **TP2:** ~6.6 GiB of layer weights per card plus a 0.35 GiB head shard; KV is 6,656 B/token/card, so the full 1M context fits even with drafter and vision on rank 0.
- **TP4:** ~3.3 GiB per card; kv_rep=2 keeps KV at 6,656 B/token/card.

## 7. Staged plan
**Stage 1: text-only bring-up, 1×, lossless greedy.**
- Files: `muse_glimmer_graph.hpp`, `muse_tu.cpp`, `model_factories.hpp`, `engine.hpp`, `b70_engine.cpp`, `gguf.hpp` (logit_scale), `gemma4_softcap_argmax.hpp` (pre_scale), `tokenizer.hpp` (ATEM, stops, add_bos), `build.sh`/`build_dev.sh`, `catalog.py`.
- Layer order:
  1. embed Q4_K, then unweighted rms
  2. per layer: rms(attn_norm), then [Q|gate] GEMV, K, V
  3. q/k head norm, RoPE on local layers only
  4. KV write (ring on local layers), GQA attention
  5. multiply by sigmoid(gate), wo
  6. fused post_attention_norm (eps 1e-8) + residual
  7. rms(ffn_norm), [gate|up], SwiGLU, down
  8. fused post_ffw_norm (1e-8) + residual
  9. final: output_norm → head → ×0.19611613 → 20·tanh(x/20) → argmax
- CPU gates (`test_shared_cpu`, host-only): config parse (39/13 SWA, RoPE only on local), `compute_tp_layout(32,2,128,{1,2,4})`, uneven FFN ranges, ring geometry, softcap+pre-scale reference, tokenizer vs `llama-tokenize`, ATEM render vs jinja2 of the GGUF template.
- Card-5 gates:
  - per-layer activation dumps vs llama.cpp (`/home/steve/src/llama.cpp-dsv41-20261108` has muse-glimmer)
  - 256-token greedy parity
  - long-context run past 2·cap with the ring poison mode
  - `.ze_info` 0-spill check on new kernels
- **Ceiling at 608 GB/s:** 14.91 GB/token (plus ~0.19 GB KV at 8K) gives **~40 tok/s** theoretical, about 34 tok/s at 85% bandwidth.

**Stage 2: DFlash-2.**
- Files: `dflash2_core.hpp` (moved out of `inkling2_dflash2.hpp`), `muse_dflash2.hpp`, tap capture + `decode_step_mtp` in the Muse graph, a 16-row-sliced splitk wrapper, Muse frequency list, `b70_cli_args.hpp` (spec ≤15).
- Gates:
  - CPU: lattice/shortlist host functions.
  - Card 5: verify rows bit-identical to serial M=1 (A/B with `B70_VERIFY_CHUNK=1`); output with `--draft` byte-identical to without; Inkling DFlash receipts unchanged after the refactor.
- Ceiling: tokens/s = (1+a)/(t_verify+t_draft), with t_draft ≈ 3–4 ms. With k=7, one 8-row SIMT pass ≈ 30–35 ms; at a≈4, about 135 tok/s.

**Stage 3: prefill XMX + TP + verify DPAS.**
- Prefill: q/gate/k/v M=256 split reuse, FA-XMX-ext, `max_prefill_chunk` 256.
- TP2/TP4 with the uneven TP4 FFN, vocab-sharded head, P2P allreduce.
- Row-invariant Q4_K DPAS family (M=1..16) used for both decode and verify. This makes k=15 verify roughly memory-bound (~32 ms at 1×).
- Gates: P2P vs host 0-ULP, TP greedy parity, M-invariance with DPAS decode, prefill throughput A/B on Card 5, multi-card benchmarks done by you (Neon).
- Decode ceilings without speculation:

| Topology | Weight bytes per card per token | Theoretical | Realistic, with 104 allreduces/token |
|---|---|---|---|
| 1× | ~15.1 GB | ~40 tok/s | ~34 tok/s |
| 2× | 7.55 GB | ~80 tok/s | ~60–65 tok/s |
| 4× | 3.78 GB | ~160 tok/s | ~95–105 tok/s |

  - With DFlash-2 (k=15, assuming a≈6): roughly 190 tok/s at 1×, 290 at 2×, ~430 at 4× (drafter-bound on rank 0).

**Stage 4: vision.**
- Files: `muse_vision.hpp`, `xe2_vit_ops.hpp` (HD96, Q4_1/Q8_0 decode), the Muse graph `add_picture`/`is_picture` (norm applied to image rows too), server wrap/dialect.
- Gates: CPU checks of the grid-size port and the permutation tables against the `mtmd-subcontext.cpp` logic; Card-5 projected-row parity vs llama-mtmd (cosine > 0.9999), plus an end-to-end image prompt that produces the same greedy text.

## Risks and open questions
- **Exact softcap arithmetic.** llama.cpp computes `ggml_scale(1/cap)` (multiply by the reciprocal), then tanh. Arcane's Gemma kernel divides exactly. This can only flip argmax ties.
- **Verify cost on SIMT.** Above 8 rows, verify is compute-bound, which is why Stage 3 needs the DPAS family.
- **Raw logits in the selector.** It follows llama.cpp, but confirm against Meta's muse-inference if acceptance looks low.
