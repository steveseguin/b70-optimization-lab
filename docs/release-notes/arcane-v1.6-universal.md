# Arcane v1.6-universal — release notes

Arcane is the lab's own inference runtime for Intel Xe2 (Arc Pro B70): one
binary (`build/arcane`) and one shared kernel layer for every supported model
family. v1.6 covers the work since the `arcane-v1.5-universal` tag at
`fcfd381a4c`, mainly Waves 15F–15S, and is built from commit `ac6d3d9e0e`. Commit `d19b0c0d9b` packaged v1.5
after the tagged commit.

## Download

| | |
| --- | --- |
| Tag | `arcane-v1.6-universal` (commit `ac6d3d9e0e`) |
| Asset | `arcane-v1.6-universal-bmg_g31-ubuntu2404-x86_64.tar.gz` |
| Size | 50,839,754 bytes (48.5 MiB) |
| SHA-256 | `c5159bd10aa5ab5805612b23eb2fb07b8941570e4b9eda45924a5e2577d464d5` |
| `manifest.json` SHA-256 | `fde206e2c6a96279a9ba3c88a2d0f2ea0609b03bc56a959d594929da109fe0ac` |
| `bin/arcane` SHA-256 | `5dd504da19d63c29902ebf333fa5b66118f2c4f5ccce4f7797c9ee390bc921a8` (117,858,080 bytes, 113 MiB) |

The bundle carries its own SYCL / Level Zero runtime: no Intel oneAPI install
is needed. `bin/b70_engine`, `bin/ink_run`, `bin/ink_run_multi` and
`bin/inkling2` are compatibility symlinks to `bin/arcane`.

```bash
sha256sum -c SHA256SUMS.txt   # from the release page
tar xzf arcane-v1.6-universal-bmg_g31-ubuntu2404-x86_64.tar.gz
```

## How to read the numbers

- **Lossless** (`--mode lossless`, the default) is bit-exact with the
  unchanged model and keeps a full 16-bit KV cache. Speculative tokens
  (DFlash-2, MTP) are always verified by the target model.
- **Balanced** (`--mode balanced`) is a lossy option. Qwen4, Qwen3.8 and
  Gemma-4 use a Q8_0 KV cache. Inkling-2-Mini keeps FP16 KV on both card
  configurations and enables NVFP4 expert kernels and, on multiple cards,
  partial tensor-parallel sums.
- **Speed** (`--mode speed`) adds further lossy shortcuts on top. Shown for
  completeness; never a headline.
- Each headline value is the arithmetic mean of decode tok/s for one user on
  three fixed prompts (code, math, prose), with `gen=256`, `ctx=8192`,
  `temp=0` and a fresh process per prompt. The sweep records GPU holders at
  startup and monitors the kernel log during each run. Headline results
  require idle cards and continuous fault-log coverage.

## Headline results (v1.6 sweep)

The tables below come from the idle-box sweep receipt
[`arcane-v1.6-sweep-receipts.json`](arcane-v1.6-sweep-receipts.json):

- `sweep_id`: `arcane-v16-sweep-20261211T013343` (host `steve-TURIND8-2L2T`,
  `git_rev` `ac6d3d9e0e`, no GPU holders at start). The GSQ-RCO-IQ3_S rows
  come from the follow-up sweep `arcane-v16-sweep-20261211T020541` and the
  Inkling-2-Mini rows from `arcane-v16-sweep-20261211T021321`, on the same
  binary and prompt set; each row's `receipt` field names its run.
- `bin_sha256`: `5dd504da19d63c29902ebf333fa5b66118f2c4f5ccce4f7797c9ee390bc921a8`,
  identical to `bin/arcane` inside the release tarball.
- `prompts_sha256`: `7c24a297650bdd3d22aa4d26bcb705e453e02ea3d9b4548fd6ebbd1847e2117c`.
- 13 lanes, 33 lane-modes, every one `status: ok`;
  `total_new_gpu_faults`: **0**.

### Qwen4-35B-A3B + DFlash-2 (`--spec 7`)

| Configuration | Lossless (KV16) | Balanced (KV8) | Speed |
| --- | --- | --- | --- |
| 1× B70 · XeBit4 (4-bit) | **306.1** | 333.2 | 387.1 |
| 2× B70 · XeBit4 (4-bit) | **395.9** | 416.3 | 525.1 |
| 4× B70 · XeBit4 (4-bit) | **473.4** | 510.2 | 592.3 |
| 1× B70 · UD-Q4_K_XL (GGUF) | **252.8** | 274.0 | 315.1 |
| 2× B70 · UD-Q4_K_XL (GGUF) | **329.5** | 385.8 | 457.9 |
| 1× B70 · GSQ-RCO-IQ3_S (16.8 GiB) | **197.9** | 341.2 | 333.1 |
| 2× B70 · GSQ-RCO-IQ3_S (16.8 GiB) | **279.6** | 423.2 | 426.0 |
| 4× B70 · Full BF16 (unquantized) | not measured: skipped (see below) | — | — |

### Flagship multi-model stack

| Configuration | Lossless (KV16) | Balanced (FP16 KV for Inkling, KV8 for Qwen3.8 and Gemma-4) |
| --- | --- | --- |
| 1× B70 · Inkling-2-Mini + DFlash-2 | **165.4** | 175.3 |
| 4× B70 · Inkling-2-Mini + DFlash-2 | **244.2** | 275.7 |
| 1× B70 · Qwen3.8-27B Q4_K_M + MTP (`--spec 3`) | **54.3** | 73.2 |
| 2× B70 · Qwen3.8-27B Q4_K_M + MTP (`--spec 3`) | **84.5** | 104.7 |
| 1× B70 · Gemma-4 26B-A4B (Q8_K_XL) | **122.1** | 122.3 |
| 2× B70 · Gemma-4 26B-A4B (Q8_K_XL) | **151.1** | 145.6 |

Values are mean decode tok/s, rounded to 0.1 from the receipt's
`mean_tps`. Lossless is the headline column. In the IQ3_S rows Balanced is
slightly above Speed on 1× (341.2 vs 333.1) because Speed's draft acceptance
was lower on these three prompts; both are recorded as measured.

**4× B70 · Full BF16:** the sweep logged this lane as skipped
(`skipped_lanes`: `qwen4-bf16-4x`, "missing files"). The 105 GiB BF16
checkpoint lives on external USB cold storage, not on the sweep's model
disk, and was deliberately not run from USB to avoid USB I/O timeouts
during a fault-monitored sweep. No number is claimed for it.

Charts, rendered by `scripts/render_arcane_v16_chart.py` from the same receipt:

- [Full chart](../assets/arcane-v1.6-b70-qwen4-chart.png)
- [Qwen4-35B-A3B + DFlash-2](../assets/arcane-v1.6-b70-qwen4-chart-qwen4-35b-a3b-dflash-2.png)
- [Flagship multi-model stack](../assets/arcane-v1.6-b70-qwen4-chart-flagship-multi-model-stack.png)

![Arcane v1.6 on Intel Arc Pro B70](../assets/arcane-v1.6-b70-qwen4-chart.png)

## Verification receipts

- **Bundle integrity:** tarball SHA-256
  `c5159bd10aa5ab5805612b23eb2fb07b8941570e4b9eda45924a5e2577d464d5`
  (50,839,754 bytes) and `manifest.json` SHA-256
  `fde206e2c6a96279a9ba3c88a2d0f2ea0609b03bc56a959d594929da109fe0ac`,
  both listed in the release `SHA256SUMS.txt`. `bin/arcane` in the tarball
  hashes to the sweep's `bin_sha256`.
- **Zero-oneAPI run:** the extracted bundle ran under `env -i` (no oneAPI
  environment) and decoded LFM3 1.7B NVFP4 at 115.41 tok/s with no new GPU
  faults.
- **Build:** 113 MiB binary (117,858,080 bytes), 38 zebins / 5,079 kernels,
  `REAL_SPILL_FIELDS=0`; `TOTAL_NEW_GPU_FAULTS=0` across the build's live runs
  and the sweep.
- **Lossless parity and mode round trip** on the 5,079-kernel Wave-15S/15R
  builds: 1×/2× Gemma-4 26B-A4B and 1×/2× Qwen3.8-27B lossless parity, 1×
  UD-Q4_K_XL lossless, and live `--serve` `Lossless(0) → Balanced(1) →
  Lossless(0)` (32/32) all `EXACT_PASS`; 4× XeBit4 and 1× IQ3_S lossless
  `EXACT_PASS` in Wave-15Q (256/256). In-place DPAS repacks restore weights
  exactly (`memcmp == 0`) when switching back to lossless. Details:
  [master tracker](../../notes/2026-12-06-master-tracker-and-north-star.md)
  sections Z47–Z49.

## What is new since v1.5

Per-wave measurements (step-time savings, kernel speedups) are in the
[master tracker](../../notes/2026-12-06-master-tracker-and-north-star.md),
sections Z36–Z49. They were taken on the binary of that wave and are not
v1.6 release numbers.

### Qwen4-35B-A3B — XeBit4 (4-bit safetensors)

- **Dense M=5..8 verify GEMVs on XMX DPAS** (Wave-15F):
  `gdn_qkv_gate`, `gdn_out` and `qsa_gate_out` run an ESIMD `xmx::dpas`
  kernel (`shared/xe2_xebit4_dpas_m8.hpp`) in balanced and speed modes;
  lossless keeps the exact path.
- **DFlash-2 drafter trunk on DPAS in every mode** (Wave-15G): `df2_trunk`
  (`Q4_0_P` + `Q8_0_P`) uses `shared/xe2_q40p_dpas_m8.hpp`. The drafter's
  tokens are verified by the target, so this speeds up lossless too with
  identical output. `qsa_qkv` keeps one fused launch on TP>1.
- **Shared expert in two DPAS launches** (Wave-15H):
  `shared/xe2_shexp_dpas_m8.hpp` replaces the per-layer FWHT launches
  (balanced/speed; no change to lossless).

### Qwen4-35B-A3B — UD-Q4_K_XL (Unsloth GGUF)

- **`Q8_0_P` shared expert and `gdn_out`/`qsa_gate_out` on DPAS** (Wave-15I,
  `shared/xe2_q80p_shexp_dpas_m8.hpp`).
- **K-quant grouped-MoE DPAS** for `Q4_K`/`Q5_K`/`Q6_K` experts (Wave-15J,
  `shared/xe2_kquant_moe_dpas_m8.hpp`), with no extra VRAM: weights are
  repacked in place and exactly restored when switching back to lossless.
- **Dense K-quant and `IQ4_XS` DPAS** for the non-MoE projections, `lm_head`
  and the drafter `lm_head` (Wave-15M,
  `shared/xe2_dense_kquant_iq4xs_dpas_m8.hpp`), also zero extra VRAM.
- **`WG_TH` tuning** of the K-quant MoE kernels for `FF=512` (Wave-15P).

### Qwen4-35B-A3B — GSQ-RCO-IQ3_S (16.8 GiB, fits one card)

- **`IQ3_S`/`IQ3_XXS` grouped-MoE DPAS** (Wave-15K,
  `shared/xe2_iq3_moe_dpas_m8.hpp`).
- **Dense DPAS** for its K-quant/`IQ4_XS` projections (Wave-15M, shared with
  UD-Q4_K_XL above).
- **`IQ2_S`/`IQ2_XS`/`IQ2_XXS`/`IQ1_M` grouped-MoE DPAS** for the last six
  non-IQ3 layers (Wave-15P, `shared/xe2_iq12_moe_dpas_m8.hpp`). Every MoE
  layer of this model now runs on XMX.

### Qwen3.8-27B (and the Qwen3.5/3.6 family)

- **Arbitrary-K `RC=4` dense K-quant DPAS** (Wave-15N): a race-free in-place
  repack handles `K` up to 17,408 with no extra VRAM, and a dedicated `RC=4`
  kernel covers `M=1..4`, which is the `--spec 2/3` MTP verify shape. Lossless
  keeps `Q6_K_P` `attn_output` exact.
- **Qwen3.5/3.6/3.8-VL native 3D M-RoPE** (Wave-15G): interleaved
  `(t, h, w)` sections `[11, 11, 10, 0]`, bit-exact on B70 for text rows;
  text-only prompts take the unchanged 1D path.
- **MTP `mrope_delta`** so MTP drafting stays aligned after images
  (Wave-15I).
- **Community VL/MTP pull requests folded:** `#261` (KV-only MTP resync
  regression suite), `#264` (per-axis vision RoPE tables), `#266`
  (`image_d2h`/`image_h2d` profiling), `#270` (validated M-RoPE span reuse),
  `#273` (adjacent-image MTP RoPE fix) — Waves 15N and 15O.

### Inkling-2-Mini

- **`NVFP4` expert GEMMs on ESIMD DPAS** (Wave-15L,
  `shared/xe2_nvfp4_moe_dpas_m8.hpp`) in balanced/speed; lossless uses no
  extra weight VRAM or workspace.
- **Automatic partial TP sums on 2×/4×** (Wave-15F): `--mode balanced|speed`
  turns on partial tensor-parallel sums with no environment variables;
  `--mode lossless` stays exact.
- **Lossless shortlist work-skipping** `#134 D17/D18` (Wave-15H): deferred
  shortlist build and dirty-tile regather, output identical.

### Gemma-4

- **PLE fusion** for E4B/E2B (Wave-15I).
- **Post-attention and 5-into-1 MoE tail fusion** across 26B-A4B, 12B and
  E4B (Wave-15J).
- **MTP drafter 4-into-1 tail fusion** (Wave-15K).

All three fusions were checked bit-identical against the unfused kernels on
B70.

### Sampling, serving and tools

- **Sampler `allowed_mask`** logit-masking hook (`shared/xe2_sampler.hpp`)
  with a 116,956-check conformance suite run on a live card, covering TP=1/2/4,
  MTP, DFlash-2 and DDTree parity (Wave-15M).
- **Community issue `#278`** (reported by thebaronofsd): `chatml_qwen`
  `<tool_call><function=name>` tool calls no longer leak the name tag;
  streaming and non-streaming agree (Wave-15N).
- **PR `#279`** planner overrides for Inkling exact-TP / replicated /
  non-compact layouts (Wave-15N); PRs `#274` and `#276` (docs and a Gemma-4
  fusion test).
- **Batched prompt tokenization** under one worker lock (serving `#130`,
  Wave-15L) and planner forwarding of Inkling `--mode balanced|speed`.
- **Open WebUI discovery:** `/api/tags`, `/api/show` (real split-GGUF size
  and digest, native `context_length`), `engine_version` in `/health`, and
  capability badges in `/ui` (Wave-15O).
- **Chart tooling:** `scripts/render_arcane_v16_chart.py` (Wave-15P) and the
  sweep that feeds it, `scripts/bench_arcane_v16_chart_sweep.py` (Wave-15Q).

### Waves 15Q, 15R and 15S

- **Qwen4 (all formats), Wave-15Q:** cross-format no-atomic HC down
  (`HcDownDpasNoAtomicKernel`), the fused FWHT HC up on DPAS for XeBit4
  (`HcUpDpasFwht16x64Kernel`, 131,072/131,072 FWHT outputs exact), and the
  vectorized GDN V2 step (`GdnFusedBaStepSyclV2Kernel`, gated to the
  non-lossless modes so lossless keeps 0-ULP parity). Files:
  `shared/xe2_hc_dpas_m8.hpp`, `shared/xe2_gdn_ba_fused.hpp`,
  `qwen4_graph.hpp`.
- **Qwen3.8-27B, Wave-15R:** zero-repack `Q8_0_P` ESIMD `xmx::dpas`
  (`shared/xe2_q8p_dpas_m8.hpp`: no extra VRAM, no repack time) for `M<=8`
  verify shapes, plus deferred `wo` `Q6_K_P → Q6_K` DPAS that is restored
  exactly on return to lossless. Also used for Qwen4 GDN/QSA `Q8_0_P`
  projections.
- **Gemma-4 26B-A4B + MTP, Wave-15S:** the `Q8_0_P` DPAS kernel generalized
  to any `K % 64 == 0` across all 17 projection sites, and an `F32` small-`N`
  ESIMD GEMM (`shared/xe2_f32_smalln.hpp`) for the MoE router, which mainly
  speeds up prefill.
- **Serving and CLI, Waves 15R–15S:** Open WebUI / Ollama `#290` (`think`
  toggle), `#291` (`eval_duration` / `prompt_eval_duration`, so Open WebUI
  shows real tok/s) and `#292` (unsupported `response_format` / `format`
  returns HTTP 400 instead of being ignored); PR `#202` (explicit
  unsupported-tool capability guard, with a regression test that it does not
  block the native `chatml_qwen` tool calls from issue `#278`); `b70` CLI `--draft <gguf>` on `run`/`serve`/`switch`/`load`,
  safetensors checkpoint directories accepted (with an `index.json`
  completeness check), Inkling `--vision` unblocked, and Gemma-4 26B-A4B
  routed to native Arcane in the catalog.

## Build and stability

- The release binary is **113 MiB (117,858,080 bytes), 38 zebins / 5,079
  kernels with zero register spill** (`REAL_SPILL_FIELDS=0`), SHA-256
  `5dd504da19d63c29902ebf333fa5b66118f2c4f5ccce4f7797c9ee390bc921a8`, the
  same binary the sweep measured. `TOTAL_NEW_GPU_FAULTS=0`.
- Every new DPAS path that rewrites weights does so in place and restores
  them exactly (`memcmp == 0`) on a switch back to lossless; no extra
  permanent VRAM.

## Earlier post-v1.5 waves (15A–15E)

Also in this release: native Gemma-4 12B multimodal vision (15A); universal
F16/BF16/F32/Q8_0 vision projectors (15B); Qwen4 fused GDN beta step,
bit-exact (15C); single-launch bit-exact fused GDN for Qwen3.5/3.6/3.8 (15D);
Qwen4 XMX DPAS HC and 4× Inkling partial `wo` P2P (15E).

## Known gaps

- The 105 GiB full-BF16 Qwen4-35B-A3B checkpoint is on external USB cold
  storage, so the "4× B70 · Full BF16" row was skipped and stays unmeasured
  until the checkpoint is staged on the fast model disk.
- Qwen4 prefill still has a 16.5 ms cliff on XeBit4 (about 28% of
  time-to-first-token), found in Wave-15S and queued for Wave-15T.
- Balanced and Speed are lossy by design; they are labelled as such and are
  never the headline.
