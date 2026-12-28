# Wave-NC4 — `NemoChonk-Nano-95B-A7B-Preview` `UD-Q4_K_XL` `0-ULP` MTP `blk.40` Speculative Decoding (`1.157×–1.370×` Warm-OS-Cache ABBA, `47.78 tok/s` `PREWARM=ram` Smoke, Exact Token Parity, `TOTAL_NEW_GPU_FAULTS=0`)

- **Host / Device:** `steve-b70s` (`1× Intel Arc Pro B70`, 32 GiB GDDR6, Card 0 `0000:43:00.0`), `Linux 7.0.0-56-generic` (`xe`)
- **Date:** `Dec 28 (UTC)` (`2026-12-28`) · receipt base `git_head = 7b0a800b6651f409798f069f58769c0e2d9d674b` · final binary SHA-256 `2fe52fae849fdab8a69f0a7dd36a55a6ccc2ddab3f439fe99f27276176b9adbd`
- **Result JSON:** [results/nemochonk-1x-wave4.json](nemochonk-1x-wave4.json) · Prior wave: [results/nemochonk-1x-wave3.md](nemochonk-1x-wave3.md) · Benchmark runner: [scripts/bench_nemochonk_nc4.py](../scripts/bench_nemochonk_nc4.py) · Graph: [arcane/src/models/nemochonk_graph.hpp](../arcane/src/models/nemochonk_graph.hpp) · Ops: [arcane/src/models/nemochonk_ops.hpp](../arcane/src/models/nemochonk_ops.hpp)
- **`WAVE_NC4_PASS=1` · `TOTAL_NEW_GPU_FAULTS=0` · `runs=28/28` (`pass=true`, `aborted_reason=null`, `fail_closed_errors=[]`, journal `4531 → 4531`)** · All runs `--kv f16 --mode lossless`, fresh one-shot processes, `100%` exact token SHA parity (`0-ULP` emitted tokens), VRAM `29.39 GiB` at both `ctx=4096` and `ctx=32768` (`vram_cap_gib=30.1`), no model server left running
- models: opus=impl+audit-fix kimi=track-b-tests+harness+closeout astra=xhigh-audit+high-final-pass carbon=design-scout+audit
- playbook: updated(playbook/PATTERNS.md, playbook/hardware/intel-bmg-g31.md)

## Headline Summary (Regimes Kept Strictly Separate)

Wave-NC4 adds the checkpoint's matched single-layer MTP block (`blk.40` of `mtp-Q8_0.gguf`, SHA-256 `634a6f417421b99bc16e02e1844e55b352406de3adbbd84e4df6fbb536ba69ce`) as a target-verified greedy drafter (`--spec 3`, `B70_NEMOCHONK_MTP_HNORM_POST=1` default). Every emitted token is chosen by the unchanged target model under `VerifyScope(true)`, with F16 KV and `0` new production kernels or register spills.

- **`warm_os_cache` regime** (`B70_NEMOCHONK_PREWARM=0`, `direct_dma=0`, `prefetch=1`, `--stage-mb 64`): **28/28 PASS, `0` GPU faults, `100%` exact token SHA parity**. `arm0` = Wave-NC3 defaults on with no drafter (`MTP=0`); `arm1` = same baseline env plus `--draft <mtp-Q8_0.gguf> --spec 3` (`hnorm_post=1`). Decode gains: **`1.1571×` golden**, **`1.2589×` code**, **`1.3704×` math**, **`1.1547×` prose**.
- **`PREWARM=ram` regime** (targeted smokes only, `PREWARM=ram` + `direct_dma=1`, `cache_slots=7148`): **`overall_ok=true`, 13/13 checks true, `zero_faults=true`**. R1 (`--spec 3`, `gen=128`) reached **`47.78 tok/s`** (`2.65 tok/step`, `79/143 = 55.2%` draft acceptance), matching Wave-NC3's full 128-token SHA `46ccaa37…` exactly; `B70_PROF=1` (R2) and `B70_NEMOCHONK_MTP=0` rollback (R3) both matched the golden SHA.
- **Regime isolation:** `warm_os_cache` and `PREWARM=ram` are reported in separate tables and **never pooled into any mean or ratio** (`regimes_never_mixed_in_means=true`). The earlier interrupted pre-recovery `20/28` campaign (`WAVE_NC4_PASS=0`, archived under the session scratch `nc4/partial_pre_reboot/`) is excluded from every number here.

## Live `warm_os_cache` Multi-Prompt ABBA ([results/nemochonk-1x-wave4.json](nemochonk-1x-wave4.json))

- **Protocol:** `0→1→1→0` fresh processes at `ctx=4096`, `B70_PROF=0`, `stage_mb=64` (`B70_NEMOCHONK_STAGE_MB=64` verified in every record's env and cross-checked by the fail-closed evaluator). Expected MTP state (`expected_hnorm_post=1`, active `mtp=3` banner and `drafted > 0` DECODE counters on `arm1`, `mtp=0` on `arm0`/rollbacks) was verified from observed output, not requested flags.
- **Pre-candidate A/A & floor:** A/A persisted before candidate arms started (`14:44:15.203102 UTC` vs candidates `14:44:15.211411 UTC`, `preregistered_thresholds_written_before_candidates=true`): `n_aa=2` (`n_runs=4`, `tok/s = 19.92 / 20.29 / 20.36 / 21.22`), `sigma_aa_log=0.0162408567`, `gross_regression_ratio_floor=0.9371017355`. `gross_regression_failures=[]`.
- **Untimed OOD warmups:** One fault-checked untimed `arm0` warmup ran before each OOD prompt's timed `0→1→1→0` block (`no_ood_warmup=false`, excluded from all means) so cold first-touch page faults do not pollute timed candidate pairs. Mean accepted drafts per target step on active non-profiled `arm1` runs: **`1.4416`** (`2.4416` emitted tokens/step).

| Prompt (`prompt_id`) | Gen | Decode `0→1→1→0` (`tok/s`) | Mean `arm0 → arm1` (`tok/s`) | Decode speedup | Prefill mean `arm0 → arm1` (`tok/s`) | Exact token SHA-256 (`arm0 == arm1`) |
|---|---:|---|---|---:|---|---|
| `golden_france` (`"The capital of France is"`) | 32 | `20.10 / 22.57 / 24.06 / 20.20` | **`20.15 → 23.32`** (raw `23.315`) | **`1.1571×`** | `10.70 → 11.25` | `c5ed0c685de3ededece369368e959a5e70d70ebe9d332498a09b230fa5497a73` |
| `ood_code` (Levenshtein two-row prompt) | 128 | `27.26 / 33.61 / 34.95 / 27.20` | **`27.23 → 34.28`** | **`1.2589×`** | `21.05 → 21.40` | `90eef2787fdff6a45f06ce2a75302fa124c6dbeb09a282db57a999687d304c6c` |
| `ood_math` (CRT proof-continuation stem) | 128 | `33.71 / 46.19 / 46.56 / 33.97` | **`33.84 → 46.38`** (raw `46.375`) | **`1.3704×`** | `32.70 → 35.20` | `85f41ce0887a745f1bc9503412f47da622037dcdbf8438b505feb7d730361466` |
| `ood_prose` (night-train / lighthouse) | 128 | `30.14 / 34.02 / 35.54 / 30.10` | **`30.12 → 34.78`** | **`1.1547×`** | `24.05 → 24.05` | `c5d3e3eb0a023cb308c31b6238111c05c01d40b1d96b3019c635d44f16fdd1b6` |

Every OOD run emitted `tokens_count == 128` (`128/128`) and `ood_parity_all_ok=true`. VRAM was **`29.39 GiB`** on all 28 receipt runs (both `arm0` SLRU default and `arm1` with the MTP drafter: SLRU sizing takes remaining budget after the drafter loads, so `arm0` and `arm1` fit under the same `30.1 GiB` cap).

### Rollbacks, Profiler Diagnostics & 32K Context Smoke (`warm_os_cache`)

All rows below emitted exact golden SHA `c5ed0c68…49a73` with `0` new GPU faults and `stage_mb=64`:

| Run (`tag` suffix) | Scope / override | Decode `tok/s` | Prefill `tok/s` | VRAM (`GiB`) | In ABBA means? |
|---|---|---:|---:|---:|---|
| `warmup_arm1` | MTP `k=3`, `hnorm_post=1` warmup | `22.52` | `10.4` | `29.39` | No |
| `prof_arm0` / `prof_arm1` | `B70_PROF=1` (`arm0` / MTP `k=3`) | `14.89` / `19.77` | `11.2` / `10.4` | `29.39` / `29.39` | No (`prof_diagnostic`) |
| `rollback_mtp0` | `B70_NEMOCHONK_MTP=0` with `--draft --spec 3` CLI | **`20.96`** | `11.2` | `29.39` | No |
| `rollback_xetile16` | `B70_NEMOCHONK_XETILE16=0` | `21.95` | `10.9` | `29.39` | No |
| `rollback_prefetch` | `B70_NEMOCHONK_PREFETCH=0` | `21.43` | `11.2` | `29.39` | No |
| `rollback_vramexpertsmib` | `B70_NEMOCHONK_VRAM_EXPERTS_MIB=0` (drafter VRAM still resident) | `8.40` | `11.7` | `7.01` | No |
| `ctx32768_smoke` | `--ctx 32768` (allocation/context smoke, not a full 32K needle) | `23.51` | `12.4` | **`29.39`** | No |

## Separate `PREWARM=ram` Targeted Smokes (`overall_ok=true`, 13/13 Checks, `zero_faults=true`)

Separate qualification runs on the final binary `2fe52fae…` (`B70_NEMOCHONK_PREWARM=ram`, anonymous-RAM expert banks + `direct_dma=1`, `cache_slots=7148`, `--kv f16 --mode lossless`, `gen` as listed; raw receipt JSON and `prewarm_ram_mtp_prof.log` archived in session scratch `nc4/`). **Never mixed with `warm_os_cache` means or speedups.**

| Smoke | Overrides (`gen`) | Decode `tok/s` | Steps / tok/step / accept | VRAM (`GiB`) | Swap delta (`MiB`) | `MemAvailable` before (`GiB`) | Token SHA-256 & parity |
|---|---|---:|---|---:|---:|---:|---|
| `R1_mtp_spec3_gen128` | defaults MTP `k=3`, `hnorm_post=1` (`gen=128`) | **`47.78`** | `48` steps, `2.65` tok/step, `79/143` (`55.2%`) | `29.39` | **`-3.52`** | `110.96` | Full 128-tok `46ccaa3797d7d17ecd1cd49aaa3711ba3186fa8953e24fa203b8061757253e1f` (`==` NC3 RAM-prewarm full SHA); prefix-32 `c5ed0c68…` == golden |
| `R2_mtp_spec3_prof` | `B70_PROF=1` (`gen=32`) | `24.59` | `13` steps, `2.38` tok/step, `18/36` (`50.0%`) | `29.39` | `0.0` | `111.29` | Exact golden `c5ed0c68…` (`PREFIX32` PASS) |
| `R3_mtp_rollback_gen32` | `B70_NEMOCHONK_MTP=0` rollback (`gen=32`) | `29.16` | non-spec decode | `29.39` | `0.0` | `111.52` | Exact golden `c5ed0c68…` (`PREFIX32` PASS) |

R1's `47.78 tok/s` vs Wave-NC3's `36.2 tok/s` RAM-prewarm smoke is a **same-regime smoke-to-smoke comparison only** (targeted single runs, `gen=128`, not an ABBA). Load times (`154.72 s` / `238.83 s` / `206.23 s`) cover anonymous RAM pre-faulting and are outside timed decode.

### R2 `B70_PROF=1` Decode Buckets (`nemochonk_dec`, 13 steps / 31 emitted tokens, `PREWARM=ram`)

Step wall `85.919 ms/step` (`36.031 ms/tok` at `2.38 tok/step`); `gpu_span=85.737 ms`, `gpu_busy=41.723 ms` (`48.7%` of span), `idle_gaps=44.014 ms`, `1,654.5` launches/step.

| GPU bucket | `ms/step` (exact) | `% wall` | Launches/step | Notes |
|---|---:|---:|---:|---|
| `h2d_copy` | **`22.91`** (`22.910`) | `26.67%` | `344.2` | `25.1 GB/s` event throughput; host `h2d_submit=35.246 ms/step` |
| `dense_q8_gemm` | **`9.81`** (`9.813`) | `11.42%` | `332.0` | Q8_0 GEMM/GEMV — NC5 planar repack target |
| `gdp_prep_rec` | **`6.77`** (`6.770`) | `7.88%` | `256.0` | NC5 GDP launch-fusion target |
| `mtp_draft` | **`6.45`** (`6.452`) | `7.51%` | `98.8` | Host timer `6.684 ms/step` — NC5 shadow-head target |
| `moe_down` | **`3.67`** (`3.666`) | `4.27%` | `54.8` | `303.6 GB/s` |
| `head` | **`3.12`** (`3.120`) | `3.63%` | `5.8` | Includes full-vocab LM head work |
| `moe_up` | **`2.60`** (`2.597`) | `3.02%` | `54.8` | `428.4 GB/s` |
| `hc` | `2.45` (`2.447`) | `2.85%` | `173.0` | — |
| `shexp` | `2.32` (`2.320`) | `2.70%` | `84.0` | — |
| `moe_pack_xetile16` | `2.03` (`2.026`) | `2.36%` | `26.8` | `283.8 GB/s` |
| `router_route` | `1.76` (`1.760`) | `2.05%` | `56.0` | — |
| `mtp_resync` | `0.182` | `0.21%` | `14.0` | KV-only drafter resync — negligible |
| `gdp_rollback` | `0.069` | `0.08%` | `1.5` | Flat D2D state restore — negligible |

Largest GPU idle gap: **`moe_down → moe_pack_xetile16` `32.905 ms/step`** (`~26.8/step`, host expert staging / H2D readiness), ahead of `shexp → moe_tables` (`8.046 ms/step`). MTP rollback (`0.069 ms`) and resync (`0.182 ms`) together cost under `0.3%` of step wall.

## What Landed (Implementation, Staged F32 Upload & Budget Controls)

- **Single-layer MTP `blk.40` drafter (`nemochonk_graph.hpp`, `nemochonk_ops.hpp`):** drafter slot `i` holds `(token i+1, hidden state of token i)`; with `n` target tokens there are `n-1` slots and the newest hidden state waits in a holding row. Each step drafts `k=3` tokens on-card, verifies `[cur_tok | drafts]` in one target pass under `VerifyScope(true)` (`M=1..k+1` rows retain exact `M=1` arithmetic), emits the longest target-argmax-matching prefix plus the target's next token, truncates verify length before a drafted stop token, and falls back to plain 1-token `forward_chunk` when `k < 1`, `P == 0`, `logits_selection_active()`, or `mtp->pos != P - 1`. Drafter phases use one RAII `Phase` wrapper overriding GPU bucket labels and host timers; `reset()` clears speculative counters; `out_tokens` reserves 4 entries before advancing state.
- **Hidden-state pairing (`hnorm_post=1` default):** `B70_NEMOCHONK_MTP_HNORM_POST=1` feeds `output_norm(hc_read(streams))` into `nextn.hnorm`; target `mtp_capture()` and chained `mtp_draft()` select the identical branch and report `hnorm_post` in the banner.
- **Flat 32-layer D2D GDP rollback:** `GdpConvStateKernel` and `GdpRecurrenceKernel` write pure-copy per-row snapshots for `m < M - 1` into a flat `[k][layer]` slab (arithmetic order unchanged). Partial-accept rollback is two flat D2D `q.memcpy`s (`d_state`, `d_conv_state`) — **`0.069 ms/step`** — instead of a 40-layer trunk replay. Snapshot stride is host-checked and spare stride `M-1` is asserted sentinel-clean in tests (`snap=false` at `M=1`).
- **Typed 1-based expert slots + zeroed guard:** drafter device buffer has **`513`** expert slots (`kExpertBytes` slot `0` memset to zero; experts packed in slots `1..512`). `RouteKernel` writes `ExpertGroup` directly on device (`slot = e + 1`, or `slot = 0` with zero weight on non-finite router scores) with `10` constant `ExpertJob{row=0, out=rank}` records — eliminating host ID readback, a repack launch, and the prior `float*` aliasing transport of `int32_t` IDs / `size_t(-1)` wrap. Slot byte offsets use `ptrdiff_t`.
- **`kv_only` prefill & resync (`mtp_append` / `mtp_follow`):** after prefill and after verify, drafter appends only K, V and indexer K (`append_kv` after `eh_proj` + `attn_norm`) from target-captured `h` at positions `[pos, pos+n)`, then calls `mtp_capture(a+1)` so drafter-chain hidden states are replaced by true target hidden states before the next draft step.
- **Exact `token_embd` / `output` sharing (`require_tied`, `nemochonk_graph.hpp:829–840`):** the drafter's `token_embd.weight` and `output.weight` are **not** uploaded a second time (saving **`1.59375 GiB`** ≈ `1.594 GiB` VRAM). `require_tied` checks GGML `type` equality, `nbytes` equality, all 4 shape dims `ne[0..3]` equality, and `memcmp == 0` on **three `64 KiB` samples** at byte offsets `0`, `(nbytes - 65536) / 2`, and `nbytes - 65536`. (This is a sampled runtime guard, not a full-tensor runtime `memcmp`; an offline full-tensor audit separately compared both full `855,638,016 B` tensors byte-for-byte and found them identical.) Any mismatch throws before upload.
- **Drafter VRAM budget & `DrainOnError` lifetimes:** drafter loads **before** SLRU expert-cache sizing; at `k=3, ctx=4096` it occupies **`1816.2 MiB`** on card (`dense 84.64 MiB`, `512` experts `1632.00 MiB`, KV `5.00 MiB`, rollback snapshots `90.56 MiB`), with `card_budget()` reserving `2560 MiB` headroom. Local `DrainOnError` guards stay armed over `io.stage` and host staging vectors until all async `q.memcpy`s from them complete (`guard.armed = upload` at construction, disarmed only after `dev->q.wait_and_throw()`), because a throwing constructor never runs `~NemoChonkGraph()`.
- **Staged `Loader::floats()` F32 upload (incident root-cause hardening):** F32 norm/vector tensors no longer DMA directly out of file-backed GGUF `mmap` pages. `Loader` allocates a **`16 MiB`** host staging vector and `Loader::floats()` calls `upload_bytes_staged` (`arcane/include/runtime/device.hpp`), which loops over bounded chunks: `memcpy` into staging → `q.memcpy` to device → **`q.wait()`** → `mf->release_pages(...)` before reusing the staging chunk. Zero direct file-backed F32 H2D paths remain in `nemochonk_graph.hpp`.
- **`--stage-mb 64` & untimed OOD warmups:** `--stage-mb` (`B70_NEMOCHONK_STAGE_MB`) is validated to integer `8..4096` before any file or GPU work, recorded in top-level receipt `stage_mb` and each record's `env`, and cross-checked by `evaluate_fail_closed` (ambient `B70_NEMOCHONK_STAGE_MB` is stripped unless explicitly requested; `--vram-cap-gib` is bounded to `(0, 30.1]`). Untimed fault-checked `arm0` warmups per OOD prompt run before timed OOD ABBA blocks and must pass their own `rc`, banner, VRAM, staging-env and journal checks. Telemetry parsers match strict single-line `DECODE`/banner patterns so post-`TEXT` text or newline-crossing regexes cannot spoof throughput, token SHA or context/VRAM provenance.

## Binary & Whole-Image `.ze_info` Diff

- **Final binary SHA-256:** `2fe52fae849fdab8a69f0a7dd36a55a6ccc2ddab3f439fe99f27276176b9adbd` (`binary_bytes = 286539560`), identical across `results/nemochonk-1x-wave4.json`, `engine_zeinfo_diff_nc4_final.json` and the `PREWARM=ram` smokes receipt. (Baseline reference in the `.ze_info` diff file: `e1f1668917d67c300058e528b4cb0a5da3bd526efe08aea642b53837e0f3a04f`.)
- **`.ze_info --baseline`:** `images=67`, `kernels=6250`, `spills=19`, `private_kernels=17`, `thread_buffer_kernels=42`, **`new_or_changed=[]`**. MTP reuses existing production kernels; the drafter added **`0`** kernels, **`0`** spills and **`0`** codegen changes on pre-existing kernels. (`spills=19 / private=17 / thread_buffer=42` are the unchanged pre-existing whole-engine baseline counts.)

## Standalone Tests & Static Gates

All counts verified on the final source state; GPU tests were re-verified after the `06:12:01` driver self-recovery with `0` new GPU faults:

| Test / gate | Result |
|---|---|
| `test_nemochonk_ops_cpu` (ASan/UBSan) | **`1,493,877 / 1,493,877` PASS** |
| `test_nemochonk_mtp_gpu` ([test source](../arcane/tests/test_nemochonk_mtp_gpu.cpp)) | **`275 / 275` PASS** (re-verified post-recovery, `0` faults; bitwise serial-vs-batched, snapshots, acceptance counts, spare-stride sentinels, typed routing) |
| `test_nemochonk_ops_gpu` | **`456 / 456` PASS** |
| `test_nemochonk_mxfp4_xetile16_gpu --skip-bench` | **`297 / 297` PASS** |
| `arcane/tests/arcane_kernel_gate.py` `env-check` | **`ok=true`** |
| `test_arcane_kernel_gate` | **`10 / 10` OK** |
| `scripts/bench_nemochonk_nc4.py --self-test` | **`140 / 140` PASS** (mutation-tested fail-closed evaluator) |

`nemochonk_mxfp4_g0_manifest.json` remains **`experimental`** (G3 `stable` still requires a second distinct model-family consumer; unchanged from Wave-NC3). Core `xetile16_v0` remains `stable` separately.

## Audits

- **Carbon Pro (`design-scout` + `audit`):** pre-implementation design scout and code/campaign review; findings folded into Track A/B and the harness.
- **Opus (`impl+audit-fix`) / Kimi (`track-b-tests+harness+closeout`):** MTP graph/ops implementation and audit fixes, standalone tests, hardened campaign runner, and this close-out.
- **Codex Astra (`xhigh` + `high` final pass):** initial `xhigh` review returned `BLOCK (P0=0 P1=5 P2=5)` (router `float*` aliasing / guard wrap, staging lifetime on throw, MTP-active receipt verification, context/VRAM fail-open, A/A & override bypasses). Code re-audit v2 and v3 closed all code and harness findings: **`CODE_VERDICT: PASS (P0=0 P1=0 P2=0)`** (all 4 v2 bypasses closed; `Loader::floats()` explicitly verified sound; 140/140 self-tests). Final read-only receipt confirm (`/tmp/nc4/astra_nc4_final_receipt.md`): **`VERDICT: PASS (P0=0 P1=0 P2=0)`** — `evaluate_fail_closed(...) == (True, [])`, all 28 raw token hashes independently verified, exact binary SHA across receipts/`.ze_info`/engine on disk, RAM smokes 13/13 with zero faults, zero protected files touched.

## Driver Incident, `06:12:01` Self-Recovery & Bounded Post-Recovery Qualification

Full hardware/driver analysis and operating rules are merged in [playbook/hardware/intel-bmg-g31.md](../playbook/hardware/intel-bmg-g31.md) (`xe` reclaim/userptr incident note); this is the wave timeline:

1. **06:01:57 — pre-incident partial run (`20/28`, archived, not the final receipt):** an earlier `warm_os_cache` pass hit a Linux `7.0.0-56-generic` `xe` lockup/fault during `warm_os_cache_ood_prose_2_arm1` after heavy OS page-cache growth. `kcompactd0` page migration entered `vma_userptr_invalidate` → `xe_vm_range_tilemask_tlb_inval`, a `b70_engine` thread entered `Dl`, and a CPU hard-locked in `xe_guc_ct_fast_path` → `g2h_read` → `memcpy_fromio`. Free RAM (`MemFree`) read only **`1.4–2.6 GiB`**, **while `MemAvailable` was still `~109–111 GiB`** (~`109 GiB` reclaimable page cache) — reclaim/compaction pressure on file-backed userptr pages, not exhaustion of `MemAvailable`. At `06:12:01` the kernel also logged `xe 0000:43:00.0: [drm] Tile0: GT0: Fault response: Unsuccessful -EFAULT` on `EngineClass: 3 bcs` (BCS copy engine). The runner's fail-fast journal guard stopped new GPU launches immediately (`WAVE_NC4_PASS=0`, `runs=20/28`); all 20 completed runs up to that point had `sha_ok=True`. This was a host `xe` driver incident, **not** an MTP token-parity mismatch.
2. **06:12:01 — kernel self-recovery (no reboot):** the `xe` driver finished its own fault recovery and deleted the device coredump itself; `D`/`Z` tasks cleared and host load average dropped to `0.12`. Kernel taint **`16384`** (`TAINT_SOFTLOCKUP`) remained set until reboot. No coredump was manually cleared before capture and no automatic reboot or sysctl change was performed.
3. **Zero-GPU fix window, then bounded health probe & clean rerun:** during the zero-GPU window the code landed staged `Loader::floats()`, `DrainOnError` guards, typed 1-based router slots and the hardened harness (`--stage-mb 64` + untimed OOD warmups). A bounded health probe (`sycl-ls` Level Zero + OpenCL online, standalone GPU tests including `test_nemochonk_mtp_gpu` `275/275` with `0` new faults) confirmed Card 0 healthy per `AGENTS.md` fault rules, after which the full clean `warm_os_cache` campaign ran with `--stage-mb 64` and completed **`28/28` with `TOTAL_NEW_GPU_FAULTS=0`**, followed by the 13/13 `PREWARM=ram` smokes with `0` faults and no swap growth. No model server was left running.

## Wave-NC5 Ready Next Levers (Projections Only — Not Yet Measured)

Wave-NC5 design scouting is complete and targets the measured R2 profile bottlenecks, all designed to preserve `0-ULP` target-verified output under `--kv f16 --mode lossless` inside the NemoChonk TU scope (none of these numbers is a measurement yet):

1. **Planar `0-ULP` `Q8_0` repack + `ldY=16896` + `launch_argmax_batched`:** targets `dense_q8_gemm` (`9.81 ms/step`) + `head` (`3.12 ms/step`) + `shexp` (`2.32 ms/step`), currently on unaligned `34 B` `Q8_0` rows at ~`289 GB/s`. Scout projection: **`-6.3 to -6.9 ms/step`**, `0 B` permanent VRAM, `0-ULP` reduction order preserved.
2. **`Q1_SYM256` / `Q2_SYM128` MTP shadow head on `mtp_draft` only:** approximate draft-head screening with unchanged exact target verification (target `mtp_draft` `6.45 ms/step`, dominated by repeated full-vocab head reads). `Q1_SYM256` is ~`102 MiB` (`~32` SLRU cache slots); scout projection **`-3.6 to -4.1 ms/step`**, still `100%` `0-ULP` because only drafting proposals change and target verify is untouched.
3. **GDP launch fusion (`256 → 64` launches/step + `32 KiB` SLM head tile):** targets `gdp_prep_rec` (`6.77 ms/step`, `256` launches/step, low occupancy of `GdpRecurrenceKernel`). Scout projection: **`-2.5 to -4.5 ms/step`**, `0 B` extra VRAM.

Combined, the design scout projects a directional path from `47.78 tok/s` (`PREWARM=ram` smoke) toward `~60–65 tok/s`, subject to two-tier micro-gating and fresh `0-ULP` ABBA qualification in Wave-NC5. Rollback for Wave-NC4 remains `B70_NEMOCHONK_MTP=0` (and `B70_NEMOCHONK_MTP_HNORM_POST=0` for the alternate branch check). No model server left running.
