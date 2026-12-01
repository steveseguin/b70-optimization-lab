# B70 Model Packages

This directory is the user-facing packaging layer over verified material in
`repro/`, `results/`, and `patches/`. A package is a small, machine-readable
front door: it names exact hardware, model, runtime, patches, commands,
evidence, and any remaining gates without duplicating their source of truth.
The `library` block supplies normalized discovery fields for the public guide
browser (family, quant, card count, OS, native/container delivery, use cases,
and either a promotion-grade measured metric or an explicit strict-benchmark
pending state). A candidate may use `featured_metric: null` plus a non-empty
`benchmark_status`; generators show the pending state and never fill it with a
diagnostic number. The `contributors` block records the exact work and
evidence carried into that package; upstream dependencies are not treated as
contributors unless a concrete contribution was adopted.

External submission additionally requires the
[hash-bound promotion attestation](../docs/promotion-attestation.md); a
performance-suite `passed` flag alone never authorizes publication.

An optional `performance_profiles` list carries measured curves. Each curve
names one metric (`decode`, `prefill`, `ttft`, or `aggregate_decode`), uses an
explicit measured x-axis (`context_tokens` by default, or
`concurrent_sequences`), links in-repository evidence, and contains at least
two ordered measured points. Aggregate curves may include `per_user_value` in
addition to their aggregate `value`. A package with only a headline omits the
list; the guide library then displays “sweep pending” instead of inventing a
curve.

A package status matters:

- `candidate`: useful on a matching expert-managed host, but one or more
  portability or clean-host gates remain;
- `starter`: clean-host replayed and eligible for an “Install guide” label;
- `preview`: intentionally unverified on the named platform, such as future
  Windows work.

## Model packages

Choose a package for its hardware requirements, commands, and contributor credits. The reproduction guide gives the workload and evidence behind each measurement.

<!-- BEGIN GENERATED PUBLIC PACKAGE HEADLINES -->
| Model and deployment | Package status | Measured headline | Exact guide |
| --- | --- | ---: | --- |
| **[Qwen3.5 4B W4A16 with its own MTP head on one or two Intel Arc Pro B70](qwen35-4b-w4a16-b70/)**<br>1&times; B70 · W4A16 (compressed-tensors INT4 weights, FP16 activations) · vLLM XPU | `candidate` · clean-host replay pending | **`191.727574 tok/s`**<br>Best qualified single-user record: MTP3, 67,248-row draft shortlist; fresh servers 191.87 / 191.58 | [reproduction guide](../repro/qwen35-4b-w4a16-b70/README.md) |
| **[LFM2.5 24B A2B Q8_0 on one Intel Arc Pro B70 (exact fast path)](lfm25-24b-a2b-q8-b70/)**<br>1&times; B70 · Q8_0 · llama.cpp SYCL + lab patch | `candidate` · clean-host replay pending | **`137.61891 tok/s`**<br>strict class-balanced decode | [reproduction guide](../repro/lfm25-24b-a2b-q8-b70/README.md) |
| **[LFM2.5 2.6B Q8_0 on one Intel Arc Pro B70](lfm25-26b-q8-b70/)**<br>1&times; B70 · Q8_0 · llama.cpp SYCL | `candidate` · clean-host replay pending | **`132.137457 tok/s`**<br>strict class-balanced decode | [reproduction guide](../repro/lfm25-26b-q8-b70/README.md) |
| **[Laguna S 2.1 INT4 with DFlash on four Intel Arc Pro B70 cards](laguna-s-2.1-int4-b70-125tps/)**<br>4&times; B70 · INT4 / BF16 KV · vLLM XPU | `candidate` · clean-host replay pending | **`125.461973 tok/s`**<br>conventional decode median | [reproduction guide](../repro/laguna-s-2.1-int4-b70-125tps-20260731/README.md) |
| **[Qwen3.5 9B W4A16 with its own MTP head on one or two Intel Arc Pro B70](qwen35-9b-w4a16-b70/)**<br>1&times; B70 · W4A16 (compressed-tensors INT4 weights, FP16 activations) · vLLM XPU | `candidate` · clean-host replay pending | **`124.084255 tok/s`**<br>Best qualified single-user record: MTP3, 67,248-row draft shortlist; fresh servers 124.04 / 124.13 | [reproduction guide](../repro/qwen35-9b-w4a16-b70/README.md) |
| **[Gemma 4 26B A4B UD-Q8_K_XL on one Intel Arc Pro B70](gemma4-26b-a4b-q8-b70/)**<br>1&times; B70 · UD-Q8_K_XL + Q4_0 MTP · llama.cpp SYCL | `candidate` · clean-host replay pending | **`122.160357 tok/s`**<br>decode (MTP-assisted) | [reproduction guide](../repro/gemma4-26b-a4b-q8-b70-125tps-20260701/README.md) |
| **[Qwen3.8 27B AutoRound INT4, fixed-K batch-invariant profile, on two Intel Arc Pro B70 cards](qwen38-27b-int4-fixed-k-tp2-b70/)**<br>2&times; B70 · AutoRound INT4 W4A16 (group 128, symmetric) · vLLM XPU | `candidate` · clean-host replay pending | **`117.528083 tok/s`**<br>Best qualified TP2 record: MTP4 with the 67k draft shortlist (R299 / R294b) | [reproduction guide](../repro/qwen38-27b-autoround-int4-b70/README.md) |
| **[Muse-Glimmer 30B Q8/WOQ with DFlash on four Intel Arc Pro B70 cards](muse-glimmer-30b-q8-woq-b70/)**<br>4&times; B70 · UD-Q8_K_XL / BF16 draft · llama.cpp SYCL | `candidate` · clean-host replay pending | **`100.3685 tok/s`**<br>pooled canonical mean | [reproduction guide](../repro/muse-glimmer-30b-q8-woq-b70-100tps-20260813/README.md) |
| **[Qwen3.5 9B FP8-dynamic with its own MTP head on one Intel Arc Pro B70](qwen35-9b-fp8-b70/)**<br>1&times; B70 · FP8-dynamic (compressed-tensors, per-channel FP8 weights, dynamic activations) · vLLM XPU | `candidate` · clean-host replay pending | **`98.139 tok/s`**<br>MTP depth 3 with the draft-only INT4 lm_head, one card, strict completions suite (center of two fresh servers, 98.251 / 98.027) | [reproduction guide](../repro/qwen35-9b-fp8-b70/README.md) |
| **[Qwen3.8 27B official FP8 on two Intel Arc Pro B70 cards](qwen38-27b-fp8-tp2-b70/)**<br>2&times; B70 · FP8 · vLLM XPU | `candidate` · clean-host replay pending | **`90.309841 tok/s`**<br>Historical writing speed · MTP depth 5 · two cards | [reproduction guide](../repro/qwen38-27b-fp8-vllm-tp2-asrock-b70/README.md) |
| **[MiniMax M2.7 AutoRound INT4 on four Intel Arc Pro B70 cards](minimax-m27-int4-autoround-b70/)**<br>4&times; B70 · AutoRound W4A16 INT4 · vLLM XPU + llm-scaler | `candidate` · clean-host replay pending | **`89.314195 tok/s`**<br>mean output throughput | [reproduction guide](../repro/minimax-m27-b70-89tps-20260520/README.md) |
| **[Qwen3.8 27B Q4_K_M + MTP2 on two Intel Arc Pro B70 cards](qwen38-27b-q4km-q4mtp-mtp2-tp2-b70/)**<br>2&times; B70 · Q4_K_M target + Q4_0 MTP draft / F16 KV · llama.cpp SYCL | `candidate` · clean-host replay pending | **`64.237301 tok/s`**<br>strict varied-prompt decode | [reproduction guide](../repro/qwen38-27b-q4km-q4mtp-mtp2-tp2-b70/README.md) |
| **[Qwen3.8 27B official FP8 on one Intel Arc Pro B70](qwen38-27b-fp8-tp1-b70/)**<br>1&times; B70 · FP8 · vLLM XPU | `candidate` · clean-host replay pending | **`54.036484 tok/s`**<br>Writing speed · MTP depth 5 · one card | [reproduction guide](../repro/qwen38-27b-fp8-vllm-tp1-b70/README.md) |
| **[Qwen3.8 27B Q4_K_M on two Intel Arc Pro B70 cards](qwen38-27b-q4km-tp2-asrock-b70/)**<br>2&times; B70 · Q4_K_M / F16 KV · llama.cpp SYCL | `candidate` · clean-host replay pending | **`49.717503 tok/s`**<br>conventional decode median | [reproduction guide](../repro/qwen38-27b-q4km-tp2-asrock-b70/README.md) |
| **[Qwen3.8 Flash-Next FP8 with lossless MTP1 and the GDN verifier rows in the kernel extension's exact serial mode, on four Intel Arc Pro B70 cards](qwen38-flash-next-fp8-tp4-mtp1-exactgdn-b70-47tps-20260913/)**<br>4&times; B70 · FP8 block-128 weights / BF16 KV · vLLM XPU | `candidate` · clean-host replay pending | **`46.85425 tok/s`**<br>class-balanced decode median | [reproduction guide](../repro/qwen38-flash-next-fp8-tp4-mtp1-exactgdn-b70-47tps-20260913/README.md) |
| **[Qwen3.8 27B Q4_K_M + MTP2 on one Intel Arc Pro B70](qwen38-27b-q4km-mtp2-tp1-b70/)**<br>1&times; B70 · Q4_K_M target + Q4_0 MTP draft · llama.cpp SYCL | `candidate` · clean-host replay pending | **`42.636988 tok/s`**<br>strict varied-prompt decode | [reproduction guide](../repro/qwen38-27b-q4km-mtp2-tp1-b70/README.md) |
| **[Qwen3.8 Flash-Next FP8 with lossless MTP1, never-routed experts host-placed and both reference Triton kernels restored, on four Intel Arc Pro B70 cards](qwen38-flash-next-fp8-tp4-mtp1-qsafused-b70-38tps-20260907/)**<br>4&times; B70 · FP8 block-128 weights / BF16 KV · vLLM XPU | `candidate` · clean-host replay pending | **`37.825654 tok/s`**<br>class-balanced decode median | [reproduction guide](../repro/qwen38-flash-next-fp8-tp4-mtp1-qsafused-b70-38tps-20260907/README.md) |
| **[Qwen3.8 27B Q8_0 + MTP2 on one Intel Arc Pro B70](qwen38-27b-q8-q4mtp-mtp2-tp1-b70/)**<br>1&times; B70 · Q8_0 target + Q4_0 MTP draft · llama.cpp SYCL | `candidate` · clean-host replay pending | **`37.062028 tok/s`**<br>strict varied-prompt decode | [reproduction guide](../repro/qwen38-27b-q8-q4mtp-mtp2-tp1-b70/README.md) |
| **[Qwen3.8 Flash-Next FP8 with lossless MTP1, never-routed experts host-placed and the Triton hyper-connection glue on four Intel Arc Pro B70 cards](qwen38-flash-next-fp8-tp4-mtp1-hctriton-b70-37tps-20260907/)**<br>4&times; B70 · FP8 block-128 weights / BF16 KV · vLLM XPU | `candidate` · clean-host replay pending | **`37.045844 tok/s`**<br>class-balanced decode median | [reproduction guide](../repro/qwen38-flash-next-fp8-tp4-mtp1-hctriton-b70-37tps-20260907/README.md) |
| **[Qwen3.8 27B Q8_0 on two Intel Arc Pro B70 cards](qwen38-27b-q8-tp2-b70/)**<br>2&times; B70 · Q8_0 / F16 KV · llama.cpp SYCL | `candidate` · clean-host replay pending | **`36.726447 tok/s`**<br>strict varied-prompt decode | [reproduction guide](../repro/qwen38-27b-q8-tp2-asrock-b70/README.md) |
| **[Qwen3.8 Flash-Next FP8 with no speculation, never-routed experts host-placed, both reference Triton kernels restored and the W13 MoE tile at the base width, on four Intel Arc Pro B70 cards](qwen38-flash-next-fp8-tp4-mtp0-w13n64-b70-34tps-20260908/)**<br>4&times; B70 · FP8 block-128 weights / BF16 KV · vLLM XPU | `candidate` · clean-host replay pending | **`34.495292 tok/s`**<br>class-balanced decode median | [reproduction guide](../repro/qwen38-flash-next-fp8-tp4-mtp0-w13n64-b70-34tps-20260908/README.md) |
| **[Qwen3.8 Flash-Next FP8 with lossless MTP1 and never-routed experts host-placed on four Intel Arc Pro B70 cards](qwen38-flash-next-fp8-tp4-mtp1-placement-b70-32tps-20260906/)**<br>4&times; B70 · FP8 block-128 weights / BF16 KV · vLLM XPU | `candidate` · clean-host replay pending | **`31.929484 tok/s`**<br>class-balanced decode median | [reproduction guide](../repro/qwen38-flash-next-fp8-tp4-mtp1-placement-b70-32tps-20260906/README.md) |
| **[Qwen3.8 27B Q4_K_M on one Intel Arc Pro B70](qwen38-27b-q4km-tp1-b70/)**<br>1&times; B70 · Q4_K_M · llama.cpp SYCL | `candidate` · clean-host replay pending | **`27.825726 tok/s`**<br>decode | [reproduction guide](../repro/qwen38-27b-q4km-tp1-b70/README.md) |
| **[Qwen3.8 Flash-Next FP8 with lossless MTP1 on four Intel Arc Pro B70 cards](qwen38-flash-next-fp8-tp4-mtp1-lossless-b70-27tps-20260905/)**<br>4&times; B70 · FP8 block-128 weights / BF16 KV · vLLM XPU | `candidate` · clean-host replay pending | **`27.048435 tok/s`**<br>class-balanced decode median | [reproduction guide](../repro/qwen38-flash-next-fp8-tp4-mtp1-lossless-b70-27tps-20260905/README.md) |
| **[Qwen3.8 27B 256K + vision + MTP draft on one Intel Arc Pro B70](qwen38-27b-256k-vision-mtp-b70/)**<br>1&times; B70 · UD-Q5_K_S (shipped) / UD-Q4_K_XL (alternative) · llama.cpp SYCL | `candidate` · clean-host replay pending | **`26.668277 tok/s`**<br>decode (MTP-assisted, full package resident) | [reproduction guide](../repro/qwen38-27b-256k-vision-mtp-b70/README.md) |
| **[Qwen3.8 27B Q8_0 on one Intel Arc Pro B70](qwen38-27b-q8-tp1-b70/)**<br>1&times; B70 · Q8_0 · llama.cpp SYCL | `candidate` · clean-host replay pending | **`19.61924 tok/s`**<br>strict varied-prompt decode | [reproduction guide](../repro/qwen38-27b-q8-tp1-b70/README.md) |
| **[Inkling-2-Mini UD-IQ4_XS — own Xe runtime, one B70 (Plain, DSpark & DFlash2)](inkling-2-mini-iq4xs-ownrt-b70/)**<br>1&times; B70 · UD-IQ4_XS · Own Xe2 SYCL/ESIMD/XMX runtime (ink_run + ink_run_multi + DFlash2/DSpark) | `candidate` · clean-host replay pending | **strict headline pending**<br>Six fresh OpenAI-compatible servers passed realistic_final_gate (cached_tokens=0, 512-token cap, 12/12 bit-identical Plain==DSpark==DFlash2): 102.94–103.67 tok/s plain, 138.59–141.44 tok/s DSpark, and 155.76–160.10 tok/s DFlash2 (1–100 class-balanced median), plus 7/7 LocalMaxxing verifiedRun=true submissions (181.8 / 180.5 / 171.6 DFlash2; 174.1 / 170.0 / 100.5 / 159.7 DSpark & Plain). Clean-host OS replay and external publication attestation remain pending. | [reproduction guide](../repro/inkling-2-mini-iq4xs-ownrt-b70/README.md) |
| **[LTX 2.5 continuous video on four B70 cards](ltx25-continuation-stream-b70-145f-20261010/)**<br>4&times; B70 · BF16 distilled weights; F32 output checks · ComfyUI / PyTorch XPU | `candidate` · clean-host replay pending | **strict headline pending**<br>Strict headline pending: scoped continuation timing only; seam/audio acceptance, sustained performance and independent replay remain open. | [reproduction guide](../repro/ltx25-continuation-stream-b70-145f-20261010/README.md) |
| **[MiniMax-H3 video with audio on two B70 cards](minimax-h3-pruned-bf16-tp2-b70-20261004/)**<br>2&times; B70 · Comfy-Org pruned BF16 denoiser + INT8 ConvRot encoder · Native diffusers / PyTorch XPU | `candidate` · clean-host replay pending | **strict headline pending**<br>Owner-approved measured batch; strict headline certification pending: baseline raw receipts and independent full-suite repeat are absent. | [reproduction guide](../repro/minimax-h3-pruned-bf16-tp2-b70-20261004/README.md) |
| **[Nemotron 3.5 Lightning 30B-A3B UD-Q4_K_M on one Intel Arc Pro B70](nemotron-35-lightning-30b-a3b-b70/)**<br>1&times; B70 · UD-Q4_K_M · llama.cpp SYCL | `candidate` · clean-host replay pending | **strict headline pending**<br>Historical August22 raw suites, canaries and server logs are now imported and hash-bound. The 72.169452/72.035976 tok/s text-delta observations remain non-headline: native-token-ID quality/determinism replay is incomplete. October19 replay was interrupted and owner-deferred; no qualified new result. | [reproduction guide](../repro/nemotron-35-lightning-30b-a3b-b70/README.md) |
| **[Ornith 1.5 35B-A3B Q4_K_M on one Intel Arc Pro B70](ornith-15-35b-a3b-q4km-b70/)**<br>1&times; B70 · Q4_K_M · llama.cpp SYCL | `candidate` · clean-host replay pending | **strict headline pending**<br>The 131.460231 tok/s two-server observation and matched patch A/B evidence remain valid scoped measurements, but the runtime produced 0/12 identical complete natural-response hashes across fresh stock servers. Keep the mechanism and context evidence; require a stable, registered cross-server oracle before assigning a strict package headline. | [reproduction guide](../repro/ornith-15-35b-a3b-q4km-b70/README.md) |
| **[Ornith 1.5 9B Q8_0 on one Intel Arc Pro B70](ornith-15-9b-q8-b70/)**<br>1&times; B70 · Q8_0 · llama.cpp SYCL | `candidate` · clean-host replay pending | **strict headline withheld**<br>Strict headline withheld after output-gate failure. Two complete fresh-server, cache-zero, 12-prompt/six-class attempts measured 49.593582 and 49.515869 tok/s and passed both objective-canary batteries, but complete token arrays matched only 8/12 across servers. | [reproduction guide](../repro/ornith-15-9b-q8-b70/README.md) |
| **[Qwen3.8 Flash-Next UD-IQ3_XXS — own runtime, one GPU](qwen38-flash-next-iq3xxs-ownrt-tp1-b70/)**<br>1&times; B70 · UD-IQ3_XXS · Own Xe runtime (packet58aj / packet165c) | `candidate` · clean-host replay pending | **strict headline pending**<br>Historical 128-token record: 37.595605 tok/s; separate full-512 timings below. Oracle parity uses BF16 recurrent state. Reference-FP32 fidelity and no-added-loss qualification remain unestablished. | [reproduction guide](../repro/qwen38-flash-next-iq3xxs-ownrt-tp1-b70/README.md) |
| **[Qwen3.8 Flash-Next UD-IQ3_XXS — own runtime, two GPUs](qwen38-flash-next-iq3xxs-ownrt-tp2-b70/)**<br>2&times; B70 · UD-IQ3_XXS · Own Xe runtime (bundle 8 / packet165) | `candidate` · clean-host replay pending | **strict headline pending**<br>Historical 128-token record: 63.611824 tok/s; separate full-512 timings below. Oracle parity uses BF16 recurrent state. Reference-FP32 fidelity and no-added-loss qualification remain unestablished. | [reproduction guide](../repro/qwen38-flash-next-iq3xxs-ownrt-tp2-b70/README.md) |
| **[SC117 Flash-Next IQ3_S — dedicated draft, three or four B70 cards](sc117-iq3s-b70-research-draft-20261028/)**<br>4&times; B70 · IQ3_S mixed GSQ-RCO · Own Xe/SYCL runtime; BMG-G31 AOT | `candidate` · clean-host replay pending | **strict headline pending**<br>Strict certified headline and context sweep pending. The later binary 9599b0 saved-continuation CPU qualification and the 2+1 gate are separate from the older frozen-source recipe; see the latest research results. | [reproduction guide](../repro/sc117-iq3s-b70-research-draft-20261028/README.md) |
<!-- END GENERATED PUBLIC PACKAGE HEADLINES -->

None is a starter package yet because its host platform path has not been
rebuilt and tested from a clean OS. Gemma additionally lacks the retained
historical server and local Q4_0 draft hashes, so it is explicitly a source
reconstruction candidate.

Package manifests are checked by `python3 tools/validate-repro-guides.py`.
The browser reads the generated [`catalog.json`](catalog.json), which must not
be edited by hand. After adding or changing a package, rebuild and validate it:

```bash
python3 tools/validate-repro-guides.py --write-package-catalog
python3 tools/sync-public-result-summary.py
```

The linked reproduction guide remains authoritative for technical details and
evidence; package files must point inward to it rather than becoming a second,
drifting recipe.
