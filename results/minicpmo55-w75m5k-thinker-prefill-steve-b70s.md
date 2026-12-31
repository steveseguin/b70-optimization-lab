# Wave 5 `[b70-w75m5k-thinker-prefill]` (v2) — MiniCPM-o 5.5 Thinker Visual Prefill Optimization (`steve-b70s`)

- **Host:** `steve-b70s` — 1× Intel Arc Pro B70 (BMG-G31, card 0, `31.9 GiB` VRAM), `icpx 2026.3`, `ocloc 26.44`
- **models:** `opus=claude-opus-5-6(high,kernels+graph+2r) kimi=k3.2-flash(high,gpu-test+bench-harness) astra=gpt-6.3-astra(high,ro-audit-v1+v2) carbon=gemini-4-pro(scout+ro-audit-v1+v2)`
- **playbook:** `no-change(uses established BMG-G31 GRF-128 column-parallel zero-SLM-loop XMX and scalarized 0-private conv+L2 patterns)`
- **Baseline binary SHA-256:** `b42ffcb5395c28d977f142808817c93809950259bf5b3d7006b2a894b2441030` (Wave 4 v2)
- **Wave 5 v2 binary SHA-256 (dual-installed):** `fb3fad06b2d95098065569823f1dad56d6bc9c6cb14880d80cc6db8107be4391` (supersedes v1 `a87e39db65440458ec99d955edd6628fec59b1c02e434450f6e913141f21572a`)
- **Receipt JSON:** [`minicpmo55-w75m5k-thinker-prefill-steve-b70s.json`](minicpmo55-w75m5k-thinker-prefill-steve-b70s.json) (single-SHA v2, `v211_receipt_audit.py --strict`, `allow_nan=False`, zero local paths)

## Summary of Changes (Strictly Owned Files, Zero New `getenv()`)

1. **`arcane/src/models/qwen35_graph.hpp`** (keeps literal `int max_slice_nums = 9;` intact):
   - Raised `PREFILL_CHUNK_LIMIT` from `512` to `768` for eligible graphs (`has_moe && tp == 1 && !has_prism && !mtp_` with `>= 1 GiB` free VRAM); **runtime `max_prefill_chunk()` remains capped at `MAX_PREFILL_CHUNK = 256` in Lossless**, while Balanced/Speed run up to `768`. Full-detail `1080p` (`M≈597`) executes in a single chunk instead of `512 + 85`.
   - Factored `moe_expert_major_eligible(lw, lo, hi)` and `moe_expert_major_active()` (single source of truth shared by `launch_moe_expert_major` and `hc_key()`).
   - **v2 Astra P1-1 fix:** Included `moe_expert_major_active()` in `hc_key().quality_mode` so Balanced/Speed raw expert-major MoE state can never cross into Lossless via the host prefix cache even when all 8 other mode-sensitive switches are pinned to `0` (`0` new `HostCacheKey` fields or bits).
   - Wired `b70::try_launch_conv1d_silu_split_l2norm_128` (both Balanced/Speed and Lossless, `0-ULP` bit-exact) with safe fallback to the 3 legacy launches.
   - Wired `b70::launch_gdn_xmx_chunk_prep_g2<prec>` for `M >= 384 && hv_local == 2 * H_k && (offset % H_k) == 0`.
   - Wired `b70::qwen35::moe_pf::try_launch_moe_em_ffn` inside `launch_routed_ffn` (Balanced/Speed, raw `Q4_K` separate `gate`/`up`, `Q4_K`/`Q6_K` `down`, `M >= 32`, `FF_exp % 256 == 0`, `E % 256 == 0`), reusing `gemv_moe_pool` and `gemv_xmx_pool` (zero edits to `xe2_gemv.hpp`).
2. **`arcane/src/models/qwen35_dense_prefill_fast.hpp`** (strictly env-free):
   - Added `namespace b70::qwen35::moe_pf` with column-parallel `WG=16, NT=1, MT=4` (`kMoeEmGroupRows = 32`, `grf_size<128>`, `sub_group_size<1>`, `denorm_allow`, **zero SLM / zero barriers in the K-loop**): `launch_moe_group_plan_em`, `launch_moe_gather_split_f16`, `MoeEmGateUpSwigluQ4Kernel` (single-pass fused Gate+Up+SwiGLU+FP16 split; reserves `2 KiB` SLM unconditionally, accessed with 1 barrier only when `d_sx_down != nullptr`), `MoeEmDownKernel<Q4_K|Q6_K>` (`Q6_K` safe 2-byte `scales`/`d` gathers), and deterministic ascending-`k` `launch_moe_em_weighted_reduce`.
   - v2 cleanup: removed redundant `FF_exp < 32 || FF_exp % 32 != 0` guard in `moe_em_args_ok` (subsumed by `FF_exp % 256 != 0`).
3. **`arcane/include/kernels/ssm/xe2_gdn_xmx.hpp`** (strictly env-free):
   - Added `GdnConvSiluL2Norm128Kernel` / `try_launch_conv1d_silu_split_l2norm_128` (`0-ULP`, 16 parallel row-splitting sub-groups/head, 0 SLM, 0 barriers, scalarized registers → `0/0/0` spills/priv/tb).
   - Added `GdnXmxChunkPrepGrouped2Kernel<PREC>` / `launch_gdn_xmx_chunk_prep_g2` (`memcmp == 0` byte-exact, deduplicates `KK^T`/`QK^T` across `H_v = 2 * H_k`).
   - v2 cleanup: widened host launcher guards to `int64_t` and added null-pointer, `q.is_in_order()`, `H_k <= 32768`, and index-range checks in `launch_gdn_xmx_chunk_prep_g2` / `try_launch_conv1d_silu_split_l2norm_128`.
4. **`arcane/tests/test_minicpmo_w75m5k_gpu.cpp`** (standalone decoupled GPU parity & microbench test; built with exact `build.sh` flag order `-fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option`; v2 adds `DevBuf` null/wait safety, even-length `median_of`, signed-zero `ulp_diff`, ascending-`k` CPU oracle, `M=384`/`M=768`, `hv_offset=16`, `num_items==0`, and isolated negative-arg checks).
5. **`arcane/tests/test_minicpmo_w75m5k_hc_key_cpu.py`** (new v2 CPU regression test extracting `moe_expert_major_eligible`, `moe_expert_major_active`, `launch_moe_expert_major`, and `hc_key` from `qwen35_graph.hpp`, including mutation check).

*Forbidden anti-patterns respected:* NO global `B70_MOE_MT=4`, NO `B70_GDN_XMX_FUSED=1`.

## `.ze_info` Audit & Standalone GPU Test (v2)

- **Full Engine `.ze_info` Diff (`arcane_zeinfo.py`):** `(74, 6574, 19, 17, 42) → (75, 6583, 19, 17, 42)` (`+1` image, `+9` kernels, **`spill_added=[]`**, **`spill_removed=[]`**, **`resource_added=[]`**, **`resource_removed=[]`**, **`wave5_nonzero_resource_kernels=[]`**).
- **Standalone v2 GPU Test (`test_minicpmo_w75m5k_gpu`):** `.ze_info` **`6/22/0/0/0`** (`spills=0, private_kernels=0, thread_buffer_kernels=0`); **`W75M5K_GPU_SUMMARY checks=282 fails=0 conv_l2=PASS chunk_prep_g2=PASS moe_em=PASS PASS`**.
  - `conv_l2` **`0-ULP`** (incl. signed zero) across 13 lengths `M ∈ {1, 2, 3, 4, 5, 16, 64, 85, 256, 384, 512, 597, 768}`: `M=64: 0.0577 → 0.0212 ms (2.722×)`, `M=256: 0.1249 → 0.0367 ms (3.404×)`, `M=512: 0.2962 → 0.0829 ms (3.572×)`, `M=597: 0.3513 → 0.0994 ms (3.532×)`.
  - `chunk_prep_g2` **`memcmp=0`** across 11 cases (`M ∈ {16, 64, 85, 256, 384, 512, 597, 768}`, `hv_offset ∈ {0, 16}`): `M=64: 0.813×`, `M=256: 0.905×`, `M=512: 1.109×` (`0.0212 → 0.0191 ms`), `M=597: 1.143×` (`0.0256 → 0.0224 ms`) (gated to `M >= 384`).
  - `moe_em` parity `rel_rmse = 0.000110–0.001089` across `Q4_K`/`Q6_K` Down, uniform/Zipf/`hot_c=130`/empty/`num_items==0`/`add=0,1`; `M=85` uniform active weight BW `426.99 GB/s` (`Q4_K`, `0.9739 ms`), `426.20 GB/s` (`Q6_K`, `1.1247 ms`).

## Unprofiled 5-Resolution ABBA (`BASE → NEW → NEW → BASE`, Separated `#790`/`#795` FPS)

*Real visual outputs:* **Balanced `5/5` (`282/282` tokens) and Lossless `5/5` bit-exact across ALL 4 legs (`base0 == new0 == new1 == base1`).**

| Mode | Resolution | Cold ViT (ms) | Raw E2E `arrival->@@FED` (ms) | Raw-E2E FPS | TTFT FPS | Committed-Turn FPS | Exact 4/4 |
|---|---|---:|---:|---:|---:|---:|---:|
| Balanced | `minicpmo_1080p` | `158.0 → 159.0` | **`471.81 → 404.40`** (`-67.4 ms`) | **`2.1195 → 2.4728`** | `2.1192 → 2.4725` | `1.1867 → 1.2904` | `True` (44) |
| Balanced | `minicpmo_720p` | `82.0 → 82.0` | **`214.24 → 193.63`** (`-20.6 ms`) | **`4.6678 → 5.1646`** | `4.6669 → 5.1635` | `2.0557 → 2.1444` | `True` (41) |
| Balanced | `minicpmo_896x896` | `53.5 → 53.0` | `163.22 → 148.43` | `6.1269 → 6.7370` | `6.1252 → 6.7351` | `1.2585 → 1.2866` | `True` (95) |
| Balanced | `minicpmo_448x448` | `11.0 → 11.0` | `65.19 → 60.17` | `15.3393 → 16.6185` | `15.3298 → 16.6077` | `3.5249 → 3.5332` | `True` (32) |
| Balanced | `vis_896` | `54.0 → 54.0` | `163.19 → 150.44` | `6.1277 → 6.6470` | `6.1264 → 6.6453` | `1.5962 → 1.6294` | `True` (70) |
| Lossless | `minicpmo_1080p` | `280.5 → 286.0` | `605.29 → 600.08` | `1.6521 → 1.6664` | `1.6519 → 1.6663` | `1.0074 → 1.0130` | `True` |
| Lossless | `minicpmo_720p` | `139.0 → 140.0` | `313.98 → 307.51` | `3.1849 → 3.2520` | `3.1845 → 3.2515` | `1.6744 → 1.6917` | `True` |
| Lossless | `minicpmo_896x896` | `93.5 → 93.5` | `246.28 → 240.79` | `4.0605 → 4.1530` | `4.0599 → 4.1522` | `0.9506 → 0.9550` | `True` |
| Lossless | `minicpmo_448x448` | `23.0 → 23.0` | `80.90 → 78.84` | `12.3613 → 12.6834` | `12.3566 → 12.6745` | `3.3161 → 3.3382` | `True` |
| Lossless | `vis_896` | `92.5 → 92.5` | `241.60 → 238.07` | `4.1390 → 4.2004` | `4.1384 → 4.1997` | `1.3781 → 1.3867` | `True` |

## Unprofiled Thinker Prefill ABBA (`restored=0`, 3 reps median/leg, 4 legs/M)

| `M` | Balanced (ms) | Balanced Speedup | Balanced tok/s | Bal Next-Tok 4/4 | Lossless (ms) | Lossless Speedup | Lossless tok/s | LL Next-Tok 4/4 |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `64` | `74.61 → 70.90` | `1.0523×` | `857.79 → 902.68` | `True` | `76.73 → 75.22` | `1.0201×` | `834.09 → 850.89` | `True` |
| `66` | `75.26 → 71.23` | `1.0566×` | `877.02 → 926.64` | `True` | `78.43 → 77.06` | `1.0178×` | `841.51 → 856.53` | `True` |
| `85` | `80.07 → 74.29` | `1.0777×` | `1061.64 → 1144.16` | `True` | `83.25 → 81.95` | `1.0159×` | `1021.02 → 1037.22` | `True` |
| `91` | `76.99 → 71.63` | `1.0748×` | `1182.05 → 1270.51` | `True` | `81.11 → 79.49` | `1.0203×` | `1122.00 → 1144.80` | `True` |
| `256` | `105.61 → 97.02` | `1.0886×` | `2424.01 → 2638.77` | `False` | `115.61 → 112.43` | `1.0283×` | `2214.34 → 2276.97` | `True` |
| `320` | `126.41 → 115.20` | `1.0973×` | `2531.55 → 2777.90` | `False` | `157.86 → 153.40` | `1.0291×` | `2027.11 → 2086.12` | `True` |
| `444` | `145.14 → 128.87` | **`1.1263×`** | `3059.22 → 3445.47` | `True` | `182.12 → 175.76` | `1.0362×` | `2438.02 → 2526.17` | `True` |
| `512` | `156.44 → 135.87` | **`1.1514×`** | `3272.92 → 3768.31` | `False` | `195.87 → 188.34` | `1.0400×` | `2614.05 → 2718.49` | `True` |
| **`597`** | **`205.40 → 161.37`** | **`1.2729×`** | **`2906.52 → 3699.69`** | `True` | `248.14 → 240.02` | **`1.0338×`** | `2405.95 → 2487.34` | `True` |

### Transparent Output-Parity Disclosure (Addressing Astra P1-2)

- **Timing vs parity separation:** Both modes win **`9/9`** lengths on latency. **Lossless** achieves **`27/27`** (`9/9`) next-token argmax exactness. **Balanced** achieves **`5/5` (`282/282` tokens)** bit-exact parity on all real visual ABBA prompts, `6/6` OCR, and **`23/27`** (`6/9` fully matching lengths) on synthetic uniform-random token prompts (`uniform_random_1000_240000`, deterministic within each binary: `base0 == base1`, `new0 == new1`):

| `M` | `rep` | `prompt_sha256` (prefix) | `base0`/`base1` | `new0`/`new1` |
|---:|---:|---|---:|---:|
| `256` | `0` | `58678a47c56511b1` | `248046` (EOS) | `198` |
| `320` | `2` | `2cf7f38e170e9dca` | `384` | `248046` (EOS) |
| `512` | `0` | `47218a3ed891208a` | `248046` (EOS) | `248080` |
| `512` | `1` | `335fdd67dcdb5c52` | `98175` | `248046` (EOS) |

- Hypothesis (no per-token logit-margin ablation recorded): Balanced/Speed expert-major MoE (`moe_em`) rounds SwiGLU and `Q6_K` Down differently from the legacy kernel (`rel_rmse = 0.000110–0.001089`), which may flip near-tied argmaxes on uniform-random token prompts (and synthetic Balanced Duplex `c93c0ecc48d7a425` vs `9b56c9b07a5061d7`). Full prompt SHA-256s are recorded in `.json`. Lossless never dispatches `moe_em` and stays separated in `hc_key()`.

## Warm `B70_PROF=1` Hotspot Delta (Balanced, Both `BASE` and `NEW` in `.json`)

`ProfAccum` reports per forward chunk (`M=597` runs `2` chunks/req [`steps=16`] on `BASE` vs `1` chunk/req [`steps=8`] on `NEW`):

| `M` | `steps` (`BASE → NEW`) | `moe_gu_down` (ms/req) | `gdn_core` (ms/req) |
|---:|---:|---:|---:|
| `64` | `8 → 8` | `26.58 → 23.23` (`1.14×`) | `10.36 → 7.51` (`1.38×`) |
| `256` | `8 → 8` | `44.52 → 36.23` (`1.23×`) | `13.19 → 9.20` (`1.43×`) |
| `444` | `8 → 8` | `60.43 → 47.76` (`1.27×`) | `18.70 → 10.97` (`1.70×`) |
| `512` | `8 → 8` | `66.75 → 52.22` (`1.28×`) | `20.36 → 11.81` (`1.72×`) |
| `597` | `16 → 8` | **`92.93 (46.46×2) → 57.20`** (`1.62×`) | **`22.72 (11.36×2) → 12.97`** (`1.75×`) |

## Exactness, Safety & Regression Gates (All Single-SHA v2)

- **Live Card-0 `hc_key()` Mode-Switch Isolation (Astra P1-1, all 8 other switches pinned `0`):** `O mode 0` → `@@OK`; Balanced cold `restored=0` → Balanced warm `restored=64` → Lossless after switch `restored=0` → Lossless warm `restored=64`; `ll_after_switch_next_tok=12180 == fresh_ll_next_tok=12180` (**PASS**).
- **Lossless ABBA `5/5` bit-exact** across all 4 legs and **Lossless Thinker prefill `27/27` (`9/9`) next-token exact**.
- **Exact Golden Anchors:** `vis_896` `64/64` (`eebe6a1d823a7fa705d556f5a7722e6c56ab03cf4a2a725de76bf62798cf8442`), `minicpmo_448x448` `32/32` (`be18396b7f4b8b6fe4e0bf64e8ec486146098de566afd9f5680eda414a8cb754`).
- **`ocr_ui_1920x1080`:** `6/6` ws+CI (New Bal, New LL, Base LL; `new_vs_base_lossless_exact=True`).
- **Duplex `SNAP`/`REWIND` (64 tokens):** All 4 legs `within_mode_exact=True` (`64/64`); **Lossless `BASE == NEW` (`c93c0ecc48d7a425`)**; Balanced synthetic differs from BASE (`c93c0ecc48d7a425` vs `9b56c9b07a5061d7`).
- **Qwen3.5-9B-Q8_0 warm 3-rep smoke (`restored=0`):** Balanced P512 `338.42 → 333.96 ms` (`1512.91 → 1533.12 tok/s`, `1.0134×`), Lossless P512 `344.23 → 338.91 ms` (`1487.38 → 1510.73 tok/s`, `1.0157×`), Lossless decode **3/3 prompts `64/64` bit-exact** (`8f52865115117a5c`, `7b880c4ef53b7342`, `4366f0a41f8f6083`).
- **VRAM Admission (`MiniCPM-o 5.5`):** `8K`: `21.23 GiB`, `131K`: `23.58 GiB`, both Balanced & Lossless PASS. Startup logs `prefill_chunk=768` (allocated trunk scratch capacity; Lossless runtime `max_prefill_chunk()` remains capped at `256`).
- **Kernel `dmesg` Xe faults:** `PRE=402 POST=402 DIFF=0`.
- **CPU/Env Gates:** `arcane_kernel_gate.py env-check --no-allowlist` `0/69`, `test_minicpmo_w75m5k_hc_key_cpu.py` PASS (incl. mutation check), `test_vision_mode_collision_and_wide_ctx.py` PASS, `test_minicpmo55_stage3{a,b,c}_cpu.py` `15/15` OK, `NEW_GETENV=0`.

## Dual Read-Only Audits

- **v1 audits:** Gemini 4 Carbon Pro `PASS_WITH_NITS (P0=0 P1=0 P2=10)`; Codex Astra 6.3 (`high`) `FAIL (P0=0 P1=2 P2=8)` → P1-1 fixed in v2, P1-2 transparently disclosed in v2.
- **v2 audits:** **Gemini 4 Carbon Pro `PASS_WITH_NITS (P0=0 P1=0 P2=7)`**; **Codex Astra 6.3 (`high`) `PASS_WITH_NITS (P0=0 P1=0 P2=7)`** — both v1 P1s verified closed, zero new regressions.
