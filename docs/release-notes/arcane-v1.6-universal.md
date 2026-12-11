# Arcane v1.6-universal — release notes (DRAFT)

> **Release draft.** The throughput tables and chart await the idle-host run of
> `scripts/bench_arcane_v16_chart_sweep.py --out-json <receipt> --out-chart <png>`.
> The build and parity gate each need their own receipt for the same binary SHA256.

Arcane is the lab's own inference runtime for Intel Xe2 (Arc Pro B70): one
binary (`build/arcane`) and one shared kernel layer for every supported model
family. v1.6 covers the work since the `arcane-v1.5-universal` tag at
`fcfd381a4c`, mainly Waves 15F–15Q. Commit `d19b0c0d9b` packaged v1.5
after the tagged commit.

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

Sweep identity and new GPU fault count come from
`[TBD: populate from v1.6 sweep receipt]` (fields `sweep_id`, `git_rev`,
`bin_sha256`, `prompts_sha256` and `total_new_gpu_faults` under `sweep`).

### Qwen4-35B-A3B + DFlash-2 (`--spec 7`)

| Configuration | Lossless (KV16) | Balanced (KV8) | Speed |
| --- | --- | --- | --- |
| 1× B70 · XeBit4 (4-bit) | [TBD: populate from v1.6 sweep receipt] | [TBD: populate from v1.6 sweep receipt] | [TBD: populate from v1.6 sweep receipt] |
| 2× B70 · XeBit4 (4-bit) | [TBD: populate from v1.6 sweep receipt] | [TBD: populate from v1.6 sweep receipt] | [TBD: populate from v1.6 sweep receipt] |
| 4× B70 · XeBit4 (4-bit) | [TBD: populate from v1.6 sweep receipt] | [TBD: populate from v1.6 sweep receipt] | [TBD: populate from v1.6 sweep receipt] |
| 1× B70 · UD-Q4_K_XL (GGUF) | [TBD: populate from v1.6 sweep receipt] | [TBD: populate from v1.6 sweep receipt] | [TBD: populate from v1.6 sweep receipt] |
| 2× B70 · UD-Q4_K_XL (GGUF) | [TBD: populate from v1.6 sweep receipt] | [TBD: populate from v1.6 sweep receipt] | [TBD: populate from v1.6 sweep receipt] |
| 1× B70 · GSQ-RCO-IQ3_S (16.8 GiB) | [TBD: populate from v1.6 sweep receipt] | [TBD: populate from v1.6 sweep receipt] | [TBD: populate from v1.6 sweep receipt] |
| 2× B70 · GSQ-RCO-IQ3_S (16.8 GiB) | [TBD: populate from v1.6 sweep receipt] | [TBD: populate from v1.6 sweep receipt] | [TBD: populate from v1.6 sweep receipt] |
| 4× B70 · Full BF16 (unquantized) | not measured: no full-BF16 checkpoint on the sweep host as of 2026-12-11 | — | — |

### Flagship multi-model stack

| Configuration | Lossless (KV16) | Balanced (FP16 KV for Inkling, KV8 for Qwen3.8 and Gemma-4) |
| --- | --- | --- |
| 1× B70 · Inkling-2-Mini + DFlash-2 | [TBD: populate from v1.6 sweep receipt] | [TBD: populate from v1.6 sweep receipt] |
| 4× B70 · Inkling-2-Mini + DFlash-2 | [TBD: populate from v1.6 sweep receipt] | [TBD: populate from v1.6 sweep receipt] |
| 1× B70 · Qwen3.8-27B Q4_K_M + MTP (`--spec 3`) | [TBD: populate from v1.6 sweep receipt] | [TBD: populate from v1.6 sweep receipt] |
| 2× B70 · Qwen3.8-27B Q4_K_M + MTP (`--spec 3`) | [TBD: populate from v1.6 sweep receipt] | [TBD: populate from v1.6 sweep receipt] |
| 1× B70 · Gemma-4 26B-A4B (Q8_K_XL) | [TBD: populate from v1.6 sweep receipt] | [TBD: populate from v1.6 sweep receipt] |
| 2× B70 · Gemma-4 26B-A4B (Q8_K_XL) | [TBD: populate from v1.6 sweep receipt] | [TBD: populate from v1.6 sweep receipt] |

Chart: `[TBD: populate from v1.6 sweep receipt]` (rendered by
`scripts/render_arcane_v16_chart.py` from the same receipt).

Lossless parity for the release binary (`MTP=0 == MTP == DFlash-2`) and the
lossless → balanced → lossless round trip await `[TBD: populate from v1.6 gate receipt]`.

## What is new since v1.5

Per-wave measurements (step-time savings, kernel speedups) are in the
[master tracker](../../notes/2026-12-06-master-tracker-and-north-star.md),
sections Z36–Z46. They were taken on the binary of that wave and are not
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

### Wave-15Q kernel work

`[TBD: confirm what Wave-15Q Track A landed before release]` — the Wave-15P
triage queued three Qwen4 kernels for promotion: `HcDownDpasNoAtomicKernel`
(all Qwen4 formats), the lossless `GdnFusedBaStepSyclV2Kernel` (all Qwen4
formats) and `HcUpDpasFwht16x64Kernel` (XeBit4). List only what ships in the
release binary.

## Build and stability

- The Wave-15P binary held **38 zebins / 5,001 kernels with zero register spill**
  (`REAL_SPILL_FIELDS=0`). Its live runs reported `TOTAL_NEW_GPU_FAULTS=0`.
- Release binary size, kernel count and spill count await
  `[TBD: populate from v1.6 build receipt]`. Match its binary SHA256 to the
  sweep's `bin_sha256`.
- Every new DPAS path that rewrites weights does so in place and restores
  them exactly (`memcmp == 0`) on a switch back to lossless; no extra
  permanent VRAM.

## Earlier post-v1.5 waves (15A–15E)

Also in this release: native Gemma-4 12B multimodal vision (15A); universal
F16/BF16/F32/Q8_0 vision projectors (15B); Qwen4 fused GDN beta step,
bit-exact (15C); single-launch bit-exact fused GDN for Qwen3.5/3.6/3.8 (15D);
Qwen4 XMX DPAS HC and 4× Inkling partial `wo` P2P (15E).

## Known gaps

- No full-BF16 Qwen4-35B-A3B checkpoint is on the sweep host, so the
  "4× B70 · Full BF16" row stays unmeasured until one is downloaded from an
  approved publisher.
- Balanced and Speed are lossy by design; they are labelled as such and are
  never the headline.
