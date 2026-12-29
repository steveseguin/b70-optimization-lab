<!-- SPDX-License-Identifier: MIT-0 -->
# Kernel header triage, IKC Phase 0a

As of 2026-12-29, on top of commit `3837588343`. This covers all 89 `.hpp` files that git tracks under
`arcane/include/kernels/`. The record for each header, with its reason, is in
[`header_triage_phase0a.json`](header_triage_phase0a.json).

## Totals

| Class | Headers | Meaning |
| --- | ---: | --- |
| graduate | 27 | Two or more model families use it, or it belongs to the Tier B, registry or video core |
| demote-to-model-src | 61 | One model family uses it; it moves next to that model's source |
| retire | 1 | No engine source uses it |

| Environment reads | Headers | Meaning |
| --- | ---: | --- |
| `clean` | 24 | None, directly or through an include |
| `direct_getenv` | 22 | Calls `getenv` itself |
| `direct_env_wrapper` | 18 | Reads the environment through a function such as `env_flag` |
| `transitive_only` | 25 | Reads nothing itself, but includes a header that does |

The last three rows are the 65 headers on `arcane/tests/kernel_gate_env_allowlist.json`.

## Headers freed by the Phase 1 split

These nine become clean by splitting `gguf.hpp -> platform.hpp` and moving the execution caps out of `device.hpp`, and by
nothing else. The allowlist drops from 65 to 56.

| Header | Class | What it needs from the split |
| --- | --- | --- |
| `dpas/xe2_q4k_uniform.hpp` | demote (Muse Glimmer) | GGML types, `prof_emit`, `DevWeight` |
| `dpas/xe2_q8p_dpas_m8.hpp` | graduate | `prof_emit` (`:353`), `GGML_Q8_0_P` (`:37,55`) |
| `dpas/xe2_q8p_qkv_grouped_m8.hpp` | demote (Qwen4) | direct `prof_emit` (`:218`) + follows `xe2_q8p_dpas_m8.hpp` |
| `dpas/xe_lpg_muse_tiles.hpp` | demote (Muse Glimmer) | follows `xe2_q4k_uniform.hpp`; `DevWeight` |
| `moe/xe2_shexp_dpas_m8.hpp` | demote (Qwen4) | GGML types |
| `norm_hc/xe2_depth_mix.hpp` | demote (Inkling-2) | `prof_emit` |
| `quant/xe2_nvfp4.hpp` | demote (Inkling-2) | `prof_emit` |
| `quant/xe2_xebit4_dpas_m8.hpp` | demote (Qwen4) | GGML types |
| `ssm/xe2_qwen35_gdn_fused.hpp` | demote (Qwen3.5) | `prof_emit` (`:253`), `GGML_Q8_0` (`:42,266`), `f16_bits_to_f32`/`mac` from `gguf.hpp` |

What the split must do for this to hold:

- `gguf.hpp` gives the GGML types and scalar helpers without `platform.hpp`.
- `prof_emit` becomes a hook supplied by the caller. Today it goes through a `thread_local` sink in `device.hpp`.
- `DevWeight` moves out of `device.hpp`.
- The include lines of the nine headers point at the new clean headers.

No kernel code changes, so the ISA should stay the same. Phase 1 has to prove that; no ISA comparison was run here.

The other 16 `transitive_only` headers stay on the allowlist:

- 15 of them include a kernel header that reads the environment itself.
- `quant/q4_0_p_repack.hpp` takes a `DeviceContext`, which reads the environment itself (`device.hpp:704,725-726`).

## Headers that graduate (27)

| Directory | Headers |
| --- | --- |
| `attention/` | `xe2_df2_attn`, `xe2_fa2_esimd`, `xe2_gqa_fa_xmx_ext`, `xe2_gqa_splitk` |
| `dpas/` | `xe2_dense_kquant_iq4xs_dpas_m8`, `xe2_gemv`, `xe2_q8p_dpas_m8`, `xe2_vit_ops`, `xe2_vit_preproc` |
| `moe/` | `xe2_gguf_moe_fast`, `xe2_iq12_moe_dpas_m8`, `xe2_iq3_moe_dpas_m8`, `xe2_kquant_moe_dpas_m8` |
| `norm_hc/` | `xe2_ops` |
| `quant/` | `xe2_iquant_gguf`, `xe2_xebit4` |
| `registry/` | `xetile16_v0` |
| `sampling/` | `json_schema_mask`, `sampler_params`, `xe2_sampler` |
| `ssm/` | `xe2_gdn_xmx` |
| `tier_b/` | `tier_b_v0_kernels` |
| `video/` | `xe2_bf16_fa2_hd128_256grf_spv`, `xe2_bf16_xmx_256grf_spv`, `xe2_video_l0_fa2`, `xe2_video_l0_gemm`, `xe2_video_ops` |

Graduate is a place to live, not a status. A header still needs its own gates before it may say `@status: stable`.

## Header to retire (1)

`dpas/xe_lpg_qwen4_q6_head.hpp`. Only `tests/test_xe_lpg_qwen4_q6_head.cpp` and its entry in
`tests/build_xe_lpg_tests.ps1` use it, and they go with it.

## Mutable state

Thirteen sites in seven headers keep state inside a kernel header:

| Header | Lines |
| --- | --- |
| `attention/xe2_gqa_splitk.hpp` | 362 |
| `attention/xe2_mla_attn.hpp` | 466 |
| `dpas/xe2_gemv.hpp` | 2762, 11382 |
| `moe/xe2_dsv41_iquant_moe_dpas.hpp` | 1685 |
| `quant/xe2_iquant_gguf.hpp` | 94, 95, 1392 |
| `quant/xe2_xebit4.hpp` | 170, 339, 362, 384 |
| `ssm/xe2_gdn_xmx.hpp` | 1047 |

## Where this differs from the plan, and what has to move first

- `docs/ikc-consensus-plan.md` names `ssm/xe2_gdn_fused.hpp` among the shared headers of Phase 2. Only Qwen4 includes it,
  so it is classified demote here.
- `attention/xe2_qsa_score_fast.hpp` and `attention/xe2_qsa_sparse_fast.hpp` belong to Qwen4, but `norm_hc/xe2_ops.hpp`
  includes them. Its QSA launches have to move out first.
- `moe/xe_lpg_qwen4_expert.hpp` is used only by the staged Windows Xe-LPG build of Qwen4. No checked-in engine source
  includes it. It is demoted, not retired, because that build still needs it.
- `video/xe2_video_l0_fa2.hpp` and its SPIR-V header have one consumer, MiniMax-H3. They stay in the video core and stay
  experimental.
- `video/xe2_video_ops.hpp:2` still says `@status: stable`. Its manifest now says experimental, because parity with
  PyTorch on real weights has not been measured.

## How it was counted

- The header list comes from `git ls-files`.
- Consumers come from the `#include` lines in `arcane/src`, `arcane/tools` and `arcane/include/runtime`, followed through
  kernel headers.
- Environment reads come from a search for `getenv` and the wrapper functions. The result matches the allowlist.
- Line numbers are those of the working tree on 2026-12-29.
