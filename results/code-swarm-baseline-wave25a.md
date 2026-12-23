# Wave-25A: 6× Intel Arc Pro B70 Code-Swarm Baseline Scoreboard

- **Engine:** `arcane/build/b70_engine` (SHA-256 `fea98dbf9b9c`)
- **Configs verified:** `24` (`TOTAL_NEW_GPU_FAULTS = 0`)
- **JSON data:** [code-swarm-baseline-wave25a.json](code-swarm-baseline-wave25a.json)
- **Workload:** OpenAI SSE streaming code-swarm (`independent` & `shared_prefix`, 2K & 8K prompts, `max_tokens=256`, `arcane/benchmarks/bench_code_swarm.py`)

**Completed requests/min** counts successful SSE responses per wall-clock minute, including responses that stop at the token limit. It does not measure code correctness or verified tasks solved. The JSON key `tasks_per_min` is retained for compatibility.

## 1. Executive Summary (Best Aggregate Output per Model × Mode × Prompt Bucket)

| Model | Mode | Prompt | Best Config | Topo | Slots | KV | Workload | C | OK/Tot | Err | Agg Out (tok/s) | Steady Dec (tok/s) | Agg Prefill (tok/s) | Hit % | Completed requests/min | TTFT p50/p95 (ms) | VRAM/card (GiB) |
|---|---|---|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS | `lossless` | 2K | `dsv41_iq2_1x6_s1_lossless` | `1x6` | 1 | `f16` | independent | 1 | 2/2 | 0 | **23.7** | 31.5 | 315.8 | 0.0% | 5.6 | 5719/5993 | 28.70 |
| DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS | `balanced` | 2K | `dsv41_iq2_1x6_s1_balanced` | `1x6` | 1 | `f16` | independent | 16 | 16/16 | 0 | **60.4** | 61.7 | 453.6 | 0.0% | 14.2 | 32706/61878 | 28.70 |
| DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS | `lossless` | 8K | `dsv41_iq2_1x6_s1_lossless_8k` | `1x6` | 1 | `f16` | shared_prefix | 1 | 2/2 | 0 | **12.2** | 19.3 | 420.4 | 0.0% | 2.9 | 15449/15494 | 28.70 |
| DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS | `balanced` | 8K | `dsv41_iq2_1x6_s1_balanced_8k` | `1x6` | 1 | `f16` | independent | 1 | 2/2 | 0 | **35.6** | 50.1 | 1550.7 | 0.0% | 8.3 | 4543/4837 | 28.70 |
| Inkling-2-Mini UD-IQ4_XS | `lossless` | 2K | `inkling2_6x1_s1_lossless` | `6x1` | 1 | `f16` | shared_prefix | 6 | 6/6 | 0 | **393.1** | 692.1 | 6648.8 | 0.0% | 92.1 | 1872/1904 | 20.27 |
| Inkling-2-Mini UD-IQ4_XS | `balanced` | 2K | `inkling2_6x1_s1_balanced` | `6x1` | 1 | `f16` | shared_prefix | 6 | 6/6 | 0 | **407.5** | 762.0 | 6679.7 | 0.0% | 95.5 | 1838/1898 | 20.27 |
| Qwen4-35B-A3B UD-Q4_K_XL | `lossless` | 2K | `qwen4_q4k_6x1_s8_lossless` | `6x1` | 8 | `f16` | shared_prefix | 6 | 6/6 | 0 | **270.4** | 766.8 | 2522.8 | 0.0% | 63.4 | 3925/3966 | 28.14 |
| Qwen4-35B-A3B UD-Q4_K_XL | `balanced` | 2K | `qwen4_q4k_6x1_s8_balanced` | `6x1` | 8 | `q8_0` | independent | 48 | 48/48 | 0 | **300.2** | 713.7 | 2584.6 | 0.0% | 70.4 | 30864/35079 | 27.98 |
| Qwen4-35B-A3B XeBit4 | `lossless` | 2K | `qwen4_xb4_6x1_s1_lossless` | `6x1` | 1 | `f16` | shared_prefix | 32 | 30/32 | 2 | **944.9** | 992.5 | 8661.7 | 0.0% | 221.4 | 3596/6873 | 21.04 |
| Qwen4-35B-A3B XeBit4 | `balanced` | 2K | `qwen4_xb4_6x1_s1_balanced` | `6x1` | 1 | `q8_0` | independent | 6 | 6/6 | 0 | **862.9** | 1077.2 | 19506.0 | 0.0% | 202.2 | 518/719 | 21.13 |
| Qwen4-35B-A3B XeBit4 | `speed` | 2K | `qwen4_xb4_6x1_s8_speed` | `6x1` | 8 | `q8_0` | shared_prefix | 6 | 6/6 | 0 | **361.1** | 1050.6 | 3442.8 | 0.0% | 84.6 | 2844/2908 | 24.14 |
| Qwen4-35B-A3B XeBit4 | `lossless` | 8K | `qwen4_xb4_6x1_s1_lossless_8k` | `6x1` | 1 | `f16` | shared_prefix | 16 | 16/16 | 0 | **427.9** | 533.9 | 13789.7 | 0.0% | 100.3 | 5152/8345 | 21.16 |
| Qwen4-35B-A3B XeBit4 | `balanced` | 8K | `qwen4_xb4_6x1_s1_balanced_8k` | `6x1` | 1 | `q8_0` | shared_prefix | 16 | 16/16 | 0 | **391.2** | 496.1 | 12216.5 | 0.0% | 91.7 | 5504/9307 | 21.14 |
| Qwen4-35B-A3B XeBit4 | `speed` | 8K | `qwen4_xb4_6x1_s8_speed_8k` | `6x1` | 8 | `q8_0` | shared_prefix | 48 | 42/48 | 6 | **97.9** | 753.2 | 2982.1 | 0.0% | 22.9 | 99492/102416 | 24.46 |

### Optimal Baseline Topology Notes
- **Qwen4-35B-A3B XeBit4:** `6×1 slots=1` wins aggregate throughput today (`944.9 tok/s` lossless, `862.9` balanced, `22,669` prefill) ONLY because wide prefill is crippled (`8×–16×` slower). On **steady decode**, `6×1 slots=8` already beats `slots=1` (`1,191.3` LL / `1,173.3` BAL vs `1,077.2` on `s1`).
- **Qwen4-35B-A3B UD-Q4_K_XL:** `6×1 slots=8` (`300.2 tok/s` balanced / `1,100.7` steady, `270.4` lossless; `27.98–28.21 GiB/card`).
- **Inkling-2-Mini UD-IQ4_XS:** `6×1 slots=1` with `dflash2` (`407.5 tok/s` balanced / `6,680` prefill; `s16/s32` wide lack `slot_chunk` and ignore `--mode/--kv`).
- **DeepSeek-V4.1-Flash-1214 UD-IQ2_XXS (`1×EP6`):** locked to `--slots 1` (`60.4 tok/s` balanced, `23.7` lossless; flat `C=1..16`, `TTFT p50 = 32.7–86.8 s` at `C=16`).

## 2. Top 6 Root-Caused Bottlenecks (Waves 25B–25E Targets)

1. **ThreadingHTTPServer.request_queue_size = 5 drops concurrent requests** (`arcane/serve/universal_server.py:8788`)
   - *Evidence:* Up to 46/96 ECONNRESET on qwen4_xb4_6x1_s16_speed and 38/96 on inkling2_6x1_s16_lossless at C=16..96.
   - *Next fix:* Set request_queue_size = 256 on ThreadingHTTPServer (1-line fix).
2. **10x-20x wide-batch prefill cliff (8-row WC cap + chunk=64 default + slot_chunk=0 fallbacks)** (`arcane/src/models/qwen4_graph.hpp:11084, arcane/serve/universal_server.py:6197-6200`)
   - *Evidence:* Qwen4 slot_chunk_rows() caps WC trunk passes to 8 rows (MV_MAX) via run_wide_target decode kernels + B70_WIDE_PREFILL_CHUNK=64 default (~2,820 tok/s on 6x1 s8 vs 22,669 tok/s on 6x1 s1, 8x slower!). Qwen4 s16 (wide_spec_layout()==false) and Inkling2 s8/s16/s32 advertise slot_chunk=0 and fall back to 1-tok/step W prefill (790-1,857 tok/s, 12x-16x slower!). Meanwhile Qwen4 s8 already beats s1 on steady_decode_tok_s (1,173-1,191 vs 1,077 tok/s).
   - *Next fix:* True M=64..512 XMX prefill_slot_chunk + raise B70_WIDE_PREFILL_CHUNK default; add slot_chunk=1 to Inkling2WideGraph.
3. **0.0% shared-prefix cache hit rate on fan-out code swarms** (`arcane/src/models/qwen4_graph.hpp:5421,5443; arcane/serve/universal_server.py:6679,9619`)
   - *Evidence:* HostPrefixCache only saves end-of-prompt / end-of-turn snapshots (never shared-prefix/LCP boundaries), multi-replica prefix affinity is disabled when replica.scheduler is not None, and W/WM cannot restore snapshots.
   - *Next fix:* Add online LCP-triggered boundary checkpointing in HostPrefixCache and enable multi-replica prefix affinity for wide replicas.
4. **Silent wide slot_ctx clamp to top_k = 2048** (`arcane/src/models/qwen4_graph.hpp:4019`)
   - *Evidence:* When B70_WIDE_SLOT_CTX is unset, wide-batch silently clamps slot_ctx to top_k=2048 even when --ctx 16384 is passed.
   - *Next fix:* Respect --ctx / fail loudly or document explicit clamp policy.
5. **Host RAM / earlyoom hazard on 6x1 multi-replica Qwen4 loads** (`/etc/default/earlyoom + qwen4_graph.hpp:2072,3198,5564`)
   - *Evidence:* Default B70_PLE_CACHE_ROWS=262144 + B70_HOST_CACHE_MB=1024 across 6 Qwen4 replicas trips earlyoom (<1.2 GiB avail, ignores swap). Capping to 32768 / 128 MiB keeps 4.1-6.9 GiB available.
   - *Next fix:* Auto-scale per-replica PLE/host-cache defaults across multi-replica launches or stagger replica loads.
6. **Model-specific capability & kernel cliffs** (`deepseek41_graph.hpp, inkling2_wide.hpp, qwen4_graph.hpp`)
   - *Evidence:* DeepSeek-V4.1-Flash-1214 is locked to --slots 1 (~58 tok/s Bal / ~23 tok/s LL flat C=1..16, TTFT p50 32.7-86.8s). Inkling2WideGraph ignores --mode/--kv (always lossless f16; s16 uses 30.06 GiB/card so s32@16K OOMs; nvfp4 experts 57.9%-59.5%, attention 14.4%-15.1%). Qwen4 s8 wide_mtp has hc_combine -> ple_host_gather 1.828 ms/step (6.2%) idle gap and dcgdn=0 / ddtree=off(dcgdn).
   - *Next fix:* Wave-25C (Inkling slot_chunk + Qwen4 PLE idle gap & dcgdn), Wave-25D (DSV41 --slots 2..16), Wave-25E (Inkling nvfp4/attn/Q8_0 KV).

## 3. Wide-Batch `health_delta` Diagnostics (`slots > 1`)

| Config | Topo | Slots | Mode | KV | `wide_steps` | `wide_chunk_steps` | `wide_prefill_pos` | `wide_mtp_tok` | Max Batch | Peak Steady (tok/s) | Peak Prefill (tok/s) | Err/Tot | VRAM/card (GiB) |
|---|---|---:|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `inkling2_6x1_s16_lossless` | `6x1` | 16 | `lossless` | `f16` | 73331 | 0 | 330834 | 0 | 10 | 430.7 | 1327.1 | 43/192 | 30.06 |
| `inkling2_6x1_s8_balanced` | `6x1` | 8 | `lossless` | `f16` | 53560 | 0 | 180839 | 0 | 7 | 375.4 | 1169.9 | 15/96 | 24.57 |
| `qwen4_q4k_3x2_s8_balanced` | `3x2` | 8 | `balanced` | `q8_0` | 4227 | 1520 | 101810 | 13241 | 8 | 393.4 | 1670.3 | 2/54 | 14.96 |
| `qwen4_q4k_6x1_s8_balanced` | `6x1` | 8 | `balanced` | `q8_0` | 16750 | 5798 | 389277 | 49861 | 8 | 1100.7 | 2897.8 | 8/204 | 27.98 |
| `qwen4_q4k_6x1_s8_lossless` | `6x1` | 8 | `lossless` | `f16` | 16238 | 5585 | 372863 | 47884 | 8 | 766.8 | 2522.8 | 16/204 | 28.21 |
| `qwen4_xb4_3x2_s8_balanced` | `3x2` | 8 | `balanced` | `q8_0` | 8665 | 3025 | 203524 | 26747 | 8 | 661.0 | 1995.9 | 3/108 | 13.46 |
| `qwen4_xb4_6x1_s16_balanced` | `6x1` | 16 | `balanced` | `q8_0` | 71429 | 0 | 308612 | 0 | 12 | 491.1 | 1722.2 | 31/192 | 20.94 |
| `qwen4_xb4_6x1_s16_speed` | `6x1` | 16 | `speed` | `q8_0` | 69919 | 0 | 259324 | 0 | 9 | 496.7 | 1856.5 | 56/192 | 20.94 |
| `qwen4_xb4_6x1_s8_balanced` | `6x1` | 8 | `balanced` | `q8_0` | 16859 | 5763 | 385230 | 49408 | 8 | 1173.3 | 3451.1 | 14/208 | 24.14 |
| `qwen4_xb4_6x1_s8_balanced_8k` | `6x1` | 8 | `balanced` | `q8_0` | 15798 | 7299 | 498258 | 17057 | 8 | 573.8 | 2944.0 | 3/70 | 24.46 |
| `qwen4_xb4_6x1_s8_lossless` | `6x1` | 8 | `lossless` | `f16` | 16976 | 5852 | 392060 | 50173 | 8 | 1191.3 | 3447.5 | 11/208 | 24.34 |
| `qwen4_xb4_6x1_s8_lossless_8k` | `6x1` | 8 | `lossless` | `f16` | 14285 | 6544 | 440022 | 15022 | 7 | 582.4 | 3098.0 | 11/70 | 25.00 |
| `qwen4_xb4_6x1_s8_speed` | `6x1` | 8 | `speed` | `q8_0` | 16367 | 5515 | 367022 | 47114 | 7 | 1050.6 | 3442.8 | 23/208 | 24.14 |
| `qwen4_xb4_6x1_s8_speed_8k` | `6x1` | 8 | `speed` | `q8_0` | 15248 | 7017 | 475869 | 16292 | 7 | 753.2 | 2982.1 | 6/70 | 24.46 |

## 4. Card-0 `B70_PROF=1` Wide Profile Summaries

### `qwen4_s8` (`/tmp/w25a_prof_qwen4_s8.log`)
- `[b70_engine] Loaded Qwen4-35B-A3B-XeBit4 (arch=qwen4exp MoE 256x8, L=41, E=2048, FF=512, H=16/2, HD=256, V=248320) on card(s) 0 [0000:03:00.0] (TP=1) | ctx=16384 slots=8 kv=q8_0 mode=balanced mtp=0 spec=dflash2(k=7) | VRAM=23.40 GiB | 13.30s`
- `[b70_engine] DFlash-2 drafter /mnt/fast-ai/llm-models/DBlaze-FT-Qwen4-35B-A3B: 81 tensors, 395158784 params, weights=q4_0_p, codebooks=q8_0 (rank 0), taps=[19,23,27,31,35]+1, tap rows=256, VRAM=0.49 GiB over 1 rank(s)`
- `[b70_engine] DFlash-2 attached: spec=7 dcgdn=0 ssm_slabs=8 state_slabs=8 lm_head=shortlist+widen(81920/rank0) verify_chunk=8 p_min=0.000 adaptive=1 tree_adapt=0 lookup_n=4 shortlist=off(mtp-shortlist) ddtree=off(dcgdn)`
- `[b70_engine] DFlash-2 wide interval: steps=192 drafted=743 accepted=310 emitted=502 AL=2.615 accept=0.417 avg_drafted=3.870 slot_accept=[0.71,0.43,0.29,0.30,0.22,0.14,0.03] | session steps=192 AL=2.615 | mtp_shortlist passes=192 widened_passes=0`
- `[B70_PROF:wide_mtp] steps=68 tokens=502 (7.38 tok/step) | wall=29.497 ms/step (3.996 ms/tok) | gpu_span=29.273 ms/step | gpu_busy=26.937 ms/step (92.0% of span) | span-busy=2.336 ms/step (tp_sync=0.009 + idle_gaps=2.328) | host_outside_gpu=0.224 ms/step | launches=1613.5/step`

| Bucket | ms/step | %wall | lnch/stp | us/lnch | GB/s |
|---|---:|---:|---:|---:|---:|
| `moe_gate_up` | 6.226 | 21.11% | 50.6 | 123.08 | 790.2 |
| `moe_down` | 3.176 | 10.77% | 61.2 | 51.92 | 783.0 |
| `qsa_attn` | 2.187 | 7.41% | 56.5 | 38.72 | 133.6 |
| `lm_head` | 2.067 | 7.01% | 2.1 | 982.83 | 261.4 |
| `gdn_qkv_gate` | 1.776 | 6.02% | 63.1 | 28.15 | 226.7 |
| `gdn_step` | 1.738 | 5.89% | 84.7 | 20.52 | 1041.9 |
| `df2_trunk` | 1.489 | 5.05% | 143.6 | 10.37 | 0.0 |
| `hc_up` | 1.475 | 5.00% | 293.9 | 5.02 | 122.3 |
| `hc_down_inject` | 1.247 | 4.23% | 170.3 | 7.32 | 147.0 |
| `gdn_out` | 0.833 | 2.82% | 63.1 | 13.20 | 160.8 |
| `shexp_down` | 0.692 | 2.35% | 140.6 | 4.92 | 32.7 |
| `shexp_gate_up` | 0.644 | 2.18% | 84.1 | 7.66 | 69.5 |

| Host Bucket | ms/step | call/stp | us/call |
|---|---:|---:|---:|
| `df2_verify` | 26.713 | 1.0 | 26713.14 |
| `df2_draft` | 2.539 | 1.0 | 2538.53 |
| `ple_host_gather` | 2.313 | 1.0 | 2312.67 |
| `df2_commit` | 0.243 | 1.0 | 242.92 |
| `argmax_wait` | 0.000 | 1.0 | 0.18 |

Top GPU idle gaps:
- `hc_combine -> ple_host_gather`: **1.828 ms/step** (1.0/step, 1827.89 us avg)
- `df2_trunk -> df2_trunk`: **0.187 ms/step** (2.8/step, 66.06 us avg)
- `df2_select -> embed_init`: **0.026 ms/step** (1.0/step, 26.05 us avg)

### `qwen4_s16` (`/tmp/w25a_prof_qwen4_s16.log`)
- `[b70_engine] Loaded Qwen4-35B-A3B-XeBit4 (arch=qwen4exp MoE 256x8, L=41, E=2048, FF=512, H=16/2, HD=256, V=248320) on card(s) 0 [0000:03:00.0] (TP=1) | ctx=16384 slots=16 kv=q8_0 mode=balanced mtp=0 | VRAM=19.90 GiB | 11.50s`
- *No `B70_PROF` block emitted (non-drafted `W` 1-tok/step path).*

### `inkling_s16` (`/tmp/w25a_prof_inkling_s16.log`)
- `[b70_engine] Loaded Inkling-2-Mini (arch=inkling2, native Inkling2WideGraph wide) on card(s) 0 [0000:03:00.0] (TP=1) | ctx=16384 slots=16 kv=f16 mode=lossless spec=none | VRAM=29.76 GiB | 24.50s`
- `[B70_PROF:inkling-wide] steps=2806 tokens=36651 (13.06 tok/step) | wall=37.706 ms/step (2.887 ms/tok) | gpu_span=37.601 ms/step | gpu_busy=37.419 ms/step (99.5% of span) | span-busy=0.182 ms/step (tp_sync=0.000 + idle_gaps=0.182) | host_outside_gpu=0.104 ms/step | launches=989.6/step`

| Bucket | ms/step | %wall | lnch/stp | us/lnch | GB/s |
|---|---:|---:|---:|---:|---:|
| `nvfp4 experts` | 22.437 | 59.51% | 176.7 | 126.98 | 0.0 |
| `attention` | 5.689 | 15.09% | 104.0 | 54.70 | 0.0 |
| `tail experts` | 2.827 | 7.50% | 30.0 | 94.32 | 0.0 |
| `dense projection` | 2.524 | 6.69% | 91.9 | 27.46 | 0.0 |
| `attention output projection` | 1.174 | 3.11% | 91.9 | 12.77 | 0.0 |
| `feedback control` | 0.887 | 2.35% | 96.0 | 9.24 | 0.0 |
| `depth mix and controls` | 0.529 | 1.40% | 157.0 | 3.37 | 0.0 |
| `router projection` | 0.411 | 1.09% | 48.0 | 8.57 | 0.0 |
| `NV input split` | 0.312 | 0.83% | 35.8 | 8.70 | 0.0 |
| `output head` | 0.241 | 0.64% | 0.8 | 295.23 | 0.0 |
| `NV grouping` | 0.144 | 0.38% | 107.4 | 1.34 | 0.0 |
| `convolution` | 0.143 | 0.38% | 49.1 | 2.91 | 0.0 |

Top GPU idle gaps:
- `depth mix and controls -> depth mix and controls`: **0.009 ms/step** (0.8/step, 11.37 us avg)
- `dense projection -> dense projection`: **0.008 ms/step** (0.8/step, 10.00 us avg)
- `depth mix and controls -> dense projection`: **0.004 ms/step** (0.8/step, 5.05 us avg)

### `inkling_s32` (`/tmp/w25a_prof_inkling_s32.log`)
- `[b70_engine] Loaded Inkling-2-Mini (arch=inkling2, native Inkling2WideGraph wide) on card(s) 0 [0000:03:00.0] (TP=1) | ctx=4096 slots=32 kv=f16 mode=lossless spec=none | VRAM=28.69 GiB | 24.63s`
- `[B70_PROF:inkling-wide] steps=1640 tokens=36079 (22.00 tok/step) | wall=44.044 ms/step (2.002 ms/tok) | gpu_span=43.935 ms/step | gpu_busy=43.741 ms/step (99.6% of span) | span-busy=0.194 ms/step (tp_sync=0.000 + idle_gaps=0.194) | host_outside_gpu=0.110 ms/step | launches=984.9/step`

| Bucket | ms/step | %wall | lnch/stp | us/lnch | GB/s |
|---|---:|---:|---:|---:|---:|
| `nvfp4 experts` | 25.489 | 57.87% | 183.0 | 139.30 | 0.0 |
| `attention` | 6.327 | 14.37% | 104.0 | 60.84 | 0.0 |
| `tail experts` | 3.333 | 7.57% | 30.1 | 110.56 | 0.0 |
| `dense projection` | 3.327 | 7.55% | 92.6 | 35.94 | 0.0 |
| `attention output projection` | 1.416 | 3.22% | 92.6 | 15.30 | 0.0 |
| `feedback control` | 1.371 | 3.11% | 96.0 | 14.28 | 0.0 |
| `output head` | 0.627 | 1.42% | 1.7 | 368.59 | 0.0 |
| `depth mix and controls` | 0.586 | 1.33% | 157.0 | 3.73 | 0.0 |
| `router projection` | 0.451 | 1.02% | 48.0 | 9.39 | 0.0 |
| `NV input split` | 0.345 | 0.78% | 30.7 | 11.23 | 0.0 |
| `convolution` | 0.192 | 0.44% | 55.9 | 3.44 | 0.0 |
| `scalar attention projection` | 0.144 | 0.33% | 1.0 | 144.06 | 0.0 |

Top GPU idle gaps:
- `depth mix and controls -> depth mix and controls`: **0.015 ms/step** (0.6/step, 23.80 us avg)
- `dense projection -> dense projection`: **0.007 ms/step** (1.0/step, 6.55 us avg)
- `depth mix and controls -> dense projection`: **0.006 ms/step** (0.8/step, 7.26 us avg)

## 5. Supplemental Notes

- dsv41_iq2_1x6_s1_lossless: saved JSON covers C=1 and C=6 cleanly (rc=0, 0 errors, 0 faults). The original C=16 run completed 2K independent C=16 (out=23.6 tok/s, prefill=173.8 tok/s, hit=0.0%, ttft_p50=86844ms, err=0, faults=0 in /tmp/w25a_deepseek41.log:13) before hitting timeout 600 (rc=124) during shared_prefix 2K C=16.
- inkling2_6x1_s32_lossless @ ctx=16384 exited rc=1 during load (OOM on 32 GiB B70; s16 already used 30.06 GiB/card because Inkling2WideGraph ignores --mode/--kv and runs lossless FP16 KV). Profiled cleanly at ctx=4096 (28.69 GiB/card).
- inkling2_6x1_s16/s32 balanced runs were skipped as exact duplicates of lossless because Inkling2WideGraph emits: WARN: native Inkling-2 runs lossless with FP16 KV; --mode/--kv ignored.

## 6. All 24 Per-Config Results

### `dsv41_iq2_1x6_s1_balanced`
- topo=`1x6`, slots=`1`, mode=`balanced`, kv=`f16`, drafter=`auto`, ctx=`32768`, vram_max=`28.70 GiB`, faults=`0`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| independent | 1806 | 1 | 2/2 | 0 | **59.1** | 69.6 | 1225.4 | 0.0% | 13.8 | 1474/1602 | 40.5 |
| independent | 1955 | 6 | 6/6 | 0 | **57.5** | 60.7 | 494.6 | 0.0% | 13.5 | 12545/22635 | 40.5 |
| independent | 1840 | 16 | 16/16 | 0 | **60.4** | 61.7 | 453.6 | 0.0% | 14.2 | 32706/61878 | 40.3 |
| shared_prefix | 1626 | 1 | 2/2 | 0 | **54.0** | 62.2 | 1260.3 | 0.0% | 12.7 | 1290/1293 | 41.5 |
| shared_prefix | 1593 | 6 | 6/6 | 0 | **58.9** | 61.9 | 462.7 | 0.0% | 14.9 | 11515/19917 | 40.5 |
| shared_prefix | 1963 | 16 | 16/16 | 0 | **56.0** | 57.1 | 450.3 | 0.0% | 13.1 | 36414/67074 | 40.5 |

### `dsv41_iq2_1x6_s1_balanced_8k`
- topo=`1x6`, slots=`1`, mode=`balanced`, kv=`f16`, drafter=`auto`, ctx=`32768`, vram_max=`28.70 GiB`, faults=`0`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| independent | 7045 | 1 | 2/2 | 0 | **35.6** | 50.1 | 1550.7 | 0.0% | 8.3 | 4543/4837 | 41.6 |
| independent | 7568 | 6 | 6/6 | 0 | **33.1** | 37.3 | 1044.8 | 0.0% | 7.8 | 24406/41642 | 42.5 |
| shared_prefix | 6494 | 1 | 2/2 | 0 | **34.2** | 47.6 | 1519.2 | 0.0% | 8.0 | 4275/4301 | 43.4 |
| shared_prefix | 8453 | 6 | 6/6 | 0 | **31.0** | 34.7 | 1093.2 | 0.0% | 7.3 | 26055/44374 | 42.6 |

### `dsv41_iq2_1x6_s1_lossless`
- topo=`1x6`, slots=`1`, mode=`lossless`, kv=`f16`, drafter=`auto`, ctx=`32768`, vram_max=`28.70 GiB`, faults=`0`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| independent | 1806 | 1 | 2/2 | 0 | **23.7** | 31.5 | 315.8 | 0.0% | 5.6 | 5719/5993 | 75.5 |
| independent | 1955 | 6 | 6/6 | 0 | **22.7** | 24.5 | 188.8 | 0.0% | 5.3 | 33795/59487 | 75.8 |
| shared_prefix | 1626 | 1 | 2/2 | 0 | **23.0** | 30.3 | 302.5 | 0.0% | 5.4 | 5375/5381 | 75.6 |
| shared_prefix | 1593 | 6 | 6/6 | 0 | **23.5** | 25.6 | 169.6 | 0.0% | 5.8 | 33183/54125 | 75.8 |

### `dsv41_iq2_1x6_s1_lossless_8k`
- topo=`1x6`, slots=`1`, mode=`lossless`, kv=`f16`, drafter=`auto`, ctx=`32768`, vram_max=`28.70 GiB`, faults=`0`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| independent | 7045 | 1 | 2/2 | 0 | **11.9** | 18.5 | 428.1 | 0.0% | 2.8 | 16458/17463 | 77.9 |
| independent | 7568 | 6 | 6/6 | 0 | **11.3** | 13.1 | 348.0 | 0.0% | 2.6 | 73816/125026 | 78.2 |
| shared_prefix | 6494 | 1 | 2/2 | 0 | **12.2** | 19.3 | 420.4 | 0.0% | 2.9 | 15449/15494 | 77.6 |
| shared_prefix | 8453 | 6 | 6/6 | 0 | **10.5** | 12.1 | 359.4 | 0.0% | 2.5 | 79673/134796 | 78.3 |

### `inkling2_6x1_s16_lossless`
- topo=`6x1`, slots=`16`, mode=`lossless`, kv=`f16`, drafter=`auto`, ctx=`16384`, vram_max=`30.06 GiB`, faults=`0`
- env: `{'B70_HOST_CACHE_MB': '128'}`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| independent | 2228 | 16 | 16/16 | 0 | **84.6** | 244.3 | 790.5 | 0.0% | 19.8 | 38179/44858 | 19.6 |
| independent | 2211 | 32 | 30/32 | 2 | **115.1** | 332.6 | 1051.6 | 0.0% | 27.0 | 56229/61900 | 26.2 |
| independent | 2215 | 48 | 45/48 | 3 | **129.9** | 325.4 | 1158.7 | 0.0% | 30.5 | 68565/77957 | 32.2 |
| independent | 2228 | 96 | 58/96 | 38 | **148.5** | 430.7 | 1327.1 | 0.0% | 34.8 | 81232/93797 | 38.7 |

### `inkling2_6x1_s1_balanced`
- topo=`6x1`, slots=`1`, mode=`balanced`, kv=`f16`, drafter=`auto`, ctx=`16384`, vram_max=`20.27 GiB`, faults=`0`
- env: `{'B70_HOST_CACHE_MB': '128'}`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| independent | 2315 | 1 | 2/2 | 0 | **78.9** | 109.4 | 1272.1 | 0.0% | 18.5 | 1820/1828 | 23.8 |
| independent | 2376 | 6 | 6/6 | 0 | **386.0** | 711.8 | 6324.7 | 0.0% | 90.5 | 1995/2200 | 23.6 |
| independent | 2228 | 16 | 16/16 | 0 | **405.1** | 482.1 | 4108.7 | 0.0% | 94.9 | 5120/8567 | 23.4 |
| shared_prefix | 2254 | 1 | 2/2 | 0 | **70.2** | 94.0 | 1209.1 | 0.0% | 16.5 | 1864/1865 | 21.2 |
| shared_prefix | 2116 | 6 | 6/6 | 0 | **407.5** | 762.0 | 6679.7 | 0.0% | 95.5 | 1838/1898 | 22.2 |
| shared_prefix | 2335 | 16 | 16/16 | 0 | **378.2** | 457.2 | 4038.4 | 0.0% | 88.7 | 5554/9227 | 23.2 |

### `inkling2_6x1_s1_lossless`
- topo=`6x1`, slots=`1`, mode=`lossless`, kv=`f16`, drafter=`auto`, ctx=`16384`, vram_max=`20.27 GiB`, faults=`0`
- env: `{'B70_HOST_CACHE_MB': '128'}`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| independent | 2315 | 1 | 2/2 | 0 | **75.9** | 103.7 | 1272.7 | 0.0% | 17.8 | 1819/1827 | 25.8 |
| independent | 2376 | 6 | 6/6 | 0 | **375.9** | 672.2 | 6486.8 | 0.0% | 88.1 | 2071/2183 | 26.8 |
| independent | 2228 | 16 | 16/16 | 0 | **380.9** | 446.4 | 3957.9 | 0.0% | 89.3 | 5281/8939 | 26.8 |
| shared_prefix | 2254 | 1 | 2/2 | 0 | **67.3** | 89.1 | 1197.8 | 0.0% | 15.8 | 1882/1885 | 24.4 |
| shared_prefix | 2116 | 6 | 6/6 | 0 | **393.1** | 692.1 | 6648.8 | 0.0% | 92.1 | 1872/1904 | 24.9 |
| shared_prefix | 2335 | 16 | 16/16 | 0 | **358.2** | 428.2 | 3909.3 | 0.0% | 84.0 | 5686/9532 | 26.2 |

### `inkling2_6x1_s8_balanced`
- topo=`6x1`, slots=`8`, mode=`lossless`, kv=`f16`, drafter=`auto`, ctx=`16384`, vram_max=`24.57 GiB`, faults=`0`
- env: `{'B70_HOST_CACHE_MB': '128'}`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| independent | 2228 | 16 | 16/16 | 0 | **85.8** | 257.1 | 790.2 | 0.0% | 20.1 | 36959/44126 | 19.5 |
| independent | 2232 | 32 | 25/32 | 7 | **92.9** | 215.2 | 842.1 | 0.0% | 21.8 | 47512/60196 | 23.2 |
| independent | 2235 | 48 | 40/48 | 8 | **128.2** | 375.4 | 1169.9 | 0.0% | 30.0 | 65776/73622 | 30.4 |

### `qwen4_q4k_3x2_s8_balanced`
- topo=`3x2`, slots=`8`, mode=`balanced`, kv=`q8_0`, drafter=`auto`, ctx=`16384`, vram_max=`14.96 GiB`, faults=`0`
- env: `{'B70_PLE_CACHE_ROWS': '65536', 'B70_HOST_CACHE_MB': '256', 'B70_WIDE_SLOT_CTX': '16384'}`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| independent | 2072 | 6 | 6/6 | 0 | **167.3** | 393.4 | 1670.3 | 0.0% | 39.2 | 6353/7359 | 25.8 |
| independent | 1964 | 16 | 16/16 | 0 | **162.0** | 333.6 | 1431.6 | 0.0% | 38.0 | 17548/21835 | 44.1 |
| independent | 1932 | 32 | 30/32 | 2 | **180.2** | 333.6 | 1407.0 | 0.0% | 42.2 | 26070/39163 | 164.0 |

### `qwen4_q4k_6x1_s8_balanced`
- topo=`6x1`, slots=`8`, mode=`balanced`, kv=`q8_0`, drafter=`auto`, ctx=`16384`, vram_max=`27.98 GiB`, faults=`0`
- env: `{'B70_PLE_CACHE_ROWS': '32768', 'B70_HOST_CACHE_MB': '128', 'B70_WIDE_SLOT_CTX': '16384'}`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| independent | 2072 | 6 | 6/6 | 0 | **242.1** | 527.4 | 2478.0 | 0.0% | 56.7 | 4159/4939 | 16.2 |
| independent | 1964 | 16 | 16/16 | 0 | **239.8** | 416.5 | 2216.9 | 0.0% | 56.2 | 10512/13971 | 39.3 |
| independent | 1932 | 32 | 30/32 | 2 | **285.4** | 632.1 | 2512.9 | 0.0% | 66.9 | 19006/22719 | 60.4 |
| independent | 1914 | 48 | 48/48 | 0 | **300.2** | 713.7 | 2584.6 | 0.0% | 70.4 | 30864/35079 | 170.1 |
| shared_prefix | 1672 | 6 | 6/6 | 0 | **295.2** | 800.9 | 2897.8 | 0.0% | 69.2 | 3389/3459 | 16.1 |
| shared_prefix | 2240 | 16 | 16/16 | 0 | **230.2** | 472.1 | 2497.3 | 0.0% | 54.0 | 13788/14310 | 36.1 |
| shared_prefix | 1784 | 32 | 32/32 | 0 | **281.8** | 673.1 | 2462.1 | 0.0% | 66.5 | 18966/23015 | 60.2 |
| shared_prefix | 2206 | 48 | 42/48 | 6 | **271.9** | 1100.7 | 2761.6 | 0.0% | 63.7 | 31959/33422 | 76.6 |

### `qwen4_q4k_6x1_s8_lossless`
- topo=`6x1`, slots=`8`, mode=`lossless`, kv=`f16`, drafter=`auto`, ctx=`16384`, vram_max=`28.21 GiB`, faults=`0`
- env: `{'B70_PLE_CACHE_ROWS': '32768', 'B70_HOST_CACHE_MB': '128', 'B70_WIDE_SLOT_CTX': '16384'}`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| independent | 2072 | 6 | 6/6 | 0 | **207.9** | 446.2 | 2110.8 | 0.0% | 48.7 | 4798/5792 | 18.5 |
| independent | 1964 | 16 | 16/16 | 0 | **213.3** | 363.1 | 2014.2 | 0.0% | 50.0 | 12196/15503 | 49.3 |
| independent | 1916 | 32 | 31/32 | 1 | **217.4** | 402.2 | 1914.3 | 0.0% | 51.0 | 22118/27923 | 83.6 |
| independent | 1923 | 48 | 43/48 | 5 | **245.4** | 540.8 | 2194.0 | 0.0% | 57.5 | 31960/36852 | 136.1 |
| shared_prefix | 1672 | 6 | 6/6 | 0 | **270.4** | 766.8 | 2522.8 | 0.0% | 63.4 | 3925/3966 | 18.4 |
| shared_prefix | 2240 | 16 | 16/16 | 0 | **200.3** | 417.6 | 2159.4 | 0.0% | 46.9 | 15537/16514 | 44.3 |
| shared_prefix | 1784 | 32 | 32/32 | 0 | **247.1** | 582.0 | 2185.5 | 0.0% | 57.9 | 21815/25452 | 81.4 |
| shared_prefix | 2210 | 48 | 38/48 | 10 | **207.3** | 505.3 | 2151.9 | 0.0% | 48.6 | 32429/38394 | 99.1 |

### `qwen4_xb4_3x2_s8_balanced`
- topo=`3x2`, slots=`8`, mode=`balanced`, kv=`q8_0`, drafter=`auto`, ctx=`16384`, vram_max=`13.46 GiB`, faults=`0`
- env: `{'B70_PLE_CACHE_ROWS': '65536', 'B70_HOST_CACHE_MB': '256', 'B70_WIDE_SLOT_CTX': '16384'}`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| independent | 2072 | 6 | 6/6 | 0 | **152.3** | 338.3 | 1499.1 | 0.0% | 35.7 | 6896/8143 | 25.3 |
| independent | 1964 | 16 | 16/16 | 0 | **174.3** | 375.8 | 1543.2 | 0.0% | 40.9 | 18157/19804 | 48.3 |
| independent | 1944 | 32 | 31/32 | 1 | **178.5** | 316.2 | 1428.1 | 0.0% | 41.8 | 25488/41241 | 148.8 |
| shared_prefix | 1672 | 6 | 6/6 | 0 | **211.7** | 661.0 | 1995.9 | 0.0% | 49.6 | 5001/5026 | 23.4 |
| shared_prefix | 2240 | 16 | 16/16 | 0 | **172.9** | 495.1 | 1818.6 | 0.0% | 40.5 | 16152/19649 | 42.5 |
| shared_prefix | 1785 | 32 | 30/32 | 2 | **219.9** | 490.0 | 1619.7 | 0.0% | 51.5 | 20333/32767 | 130.6 |

### `qwen4_xb4_6x1_s16_balanced`
- topo=`6x1`, slots=`16`, mode=`balanced`, kv=`q8_0`, drafter=`none`, ctx=`16384`, vram_max=`20.94 GiB`, faults=`0`
- env: `{'B70_PLE_CACHE_ROWS': '32768', 'B70_HOST_CACHE_MB': '128', 'B70_WIDE_SLOT_CTX': '16384'}`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| independent | 1964 | 16 | 16/16 | 0 | **152.9** | 332.4 | 1286.4 | 0.0% | 35.8 | 20054/24208 | 11.6 |
| independent | 1931 | 32 | 30/32 | 2 | **200.2** | 412.9 | 1601.7 | 0.0% | 46.9 | 27485/35635 | 16.4 |
| independent | 1909 | 48 | 43/48 | 5 | **213.1** | 417.1 | 1657.4 | 0.0% | 50.0 | 36364/44654 | 20.3 |
| independent | 1906 | 96 | 72/96 | 24 | **224.7** | 491.1 | 1722.2 | 0.0% | 52.7 | 63436/75021 | 39.7 |

### `qwen4_xb4_6x1_s16_speed`
- topo=`6x1`, slots=`16`, mode=`speed`, kv=`q8_0`, drafter=`none`, ctx=`16384`, vram_max=`20.94 GiB`, faults=`0`
- env: `{'B70_PLE_CACHE_ROWS': '32768', 'B70_HOST_CACHE_MB': '128', 'B70_WIDE_SLOT_CTX': '16384'}`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| independent | 1964 | 16 | 16/16 | 0 | **158.9** | 341.6 | 1337.6 | 0.0% | 37.2 | 18031/23154 | 11.3 |
| independent | 1932 | 32 | 31/32 | 1 | **212.2** | 410.2 | 1700.0 | 0.0% | 49.8 | 25896/33200 | 15.3 |
| independent | 1883 | 48 | 39/48 | 9 | **239.4** | 496.7 | 1856.5 | 0.0% | 56.1 | 29804/38079 | 18.6 |
| independent | 1891 | 96 | 50/96 | 46 | **234.5** | 486.4 | 1806.6 | 0.0% | 55.0 | 40132/50253 | 22.1 |

### `qwen4_xb4_6x1_s1_balanced`
- topo=`6x1`, slots=`1`, mode=`balanced`, kv=`q8_0`, drafter=`auto`, ctx=`16384`, vram_max=`21.14 GiB`, faults=`0`
- env: `{'B70_PLE_CACHE_ROWS': '32768', 'B70_HOST_CACHE_MB': '128'}`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| independent | 2416 | 1 | 2/2 | 0 | **155.8** | 186.1 | 3926.9 | 0.0% | 36.5 | 615/678 | 14.2 |
| independent | 2362 | 6 | 6/6 | 0 | **862.9** | 1077.2 | 19506.0 | 0.0% | 202.2 | 518/719 | 13.2 |
| independent | 2495 | 16 | 16/16 | 0 | **739.0** | 791.3 | 9154.9 | 0.0% | 173.2 | 2287/4262 | 13.5 |
| independent | 2592 | 32 | 29/32 | 3 | **759.3** | 787.7 | 8590.7 | 0.0% | 178.0 | 4087/7764 | 13.5 |
| shared_prefix | 2266 | 1 | 2/2 | 0 | **164.3** | 191.7 | 5011.2 | 0.0% | 38.5 | 452/456 | 13.1 |
| shared_prefix | 1988 | 6 | 6/6 | 0 | **859.2** | 1121.7 | 22669.4 | 0.0% | 201.4 | 464/517 | 13.5 |
| shared_prefix | 2239 | 16 | 16/16 | 0 | **782.2** | 857.9 | 8552.7 | 0.0% | 183.3 | 2086/3997 | 13.2 |
| shared_prefix | 2000 | 32 | 31/32 | 1 | **859.1** | 899.6 | 7655.5 | 0.0% | 201.3 | 3574/6317 | 13.8 |

### `qwen4_xb4_6x1_s1_balanced_8k`
- topo=`6x1`, slots=`1`, mode=`balanced`, kv=`q8_0`, drafter=`auto`, ctx=`16384`, vram_max=`21.14 GiB`, faults=`0`
- env: `{'B70_PLE_CACHE_ROWS': '32768', 'B70_HOST_CACHE_MB': '128'}`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| independent | 7901 | 6 | 6/6 | 0 | **343.5** | 704.0 | 14234.6 | 0.0% | 80.5 | 2987/3293 | 13.2 |
| independent | 7588 | 16 | 16/16 | 0 | **320.5** | 380.9 | 10423.0 | 0.0% | 75.1 | 6111/10676 | 13.5 |
| shared_prefix | 8809 | 6 | 6/6 | 0 | **368.9** | 1117.2 | 17097.4 | 0.0% | 86.5 | 2906/3073 | 13.9 |
| shared_prefix | 7212 | 16 | 16/16 | 0 | **391.2** | 496.1 | 12216.5 | 0.0% | 91.7 | 5504/9307 | 13.6 |

### `qwen4_xb4_6x1_s1_lossless`
- topo=`6x1`, slots=`1`, mode=`lossless`, kv=`f16`, drafter=`auto`, ctx=`16384`, vram_max=`21.04 GiB`, faults=`0`
- env: `{'B70_PLE_CACHE_ROWS': '32768', 'B70_HOST_CACHE_MB': '128'}`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| independent | 2416 | 1 | 2/2 | 0 | **145.9** | 181.2 | 3325.2 | 0.0% | 34.2 | 727/757 | 15.4 |
| independent | 2362 | 6 | 6/6 | 0 | **742.0** | 1065.2 | 15168.8 | 0.0% | 173.9 | 823/922 | 14.2 |
| independent | 2495 | 16 | 16/16 | 0 | **729.4** | 783.6 | 8900.6 | 0.0% | 170.9 | 2442/4454 | 14.2 |
| independent | 2471 | 32 | 23/32 | 9 | **802.9** | 851.2 | 9091.3 | 0.0% | 188.2 | 2677/5988 | 14.4 |
| shared_prefix | 2266 | 1 | 2/2 | 0 | **152.7** | 180.8 | 4230.0 | 0.0% | 35.8 | 536/538 | 14.3 |
| shared_prefix | 1988 | 6 | 6/6 | 0 | **900.8** | 1214.5 | 21618.3 | 0.0% | 211.1 | 525/547 | 13.7 |
| shared_prefix | 2239 | 16 | 16/16 | 0 | **807.5** | 901.2 | 9176.2 | 0.0% | 189.2 | 2140/3837 | 13.9 |
| shared_prefix | 2000 | 32 | 30/32 | 2 | **944.9** | 992.5 | 8661.7 | 0.0% | 221.4 | 3596/6873 | 14.2 |

### `qwen4_xb4_6x1_s1_lossless_8k`
- topo=`6x1`, slots=`1`, mode=`lossless`, kv=`f16`, drafter=`auto`, ctx=`16384`, vram_max=`21.16 GiB`, faults=`0`
- env: `{'B70_PLE_CACHE_ROWS': '32768', 'B70_HOST_CACHE_MB': '128'}`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| independent | 7901 | 6 | 6/6 | 0 | **382.4** | 750.3 | 16215.5 | 0.0% | 89.6 | 2718/2892 | 14.2 |
| independent | 7588 | 16 | 16/16 | 0 | **357.1** | 425.9 | 11496.5 | 0.0% | 83.7 | 5793/10395 | 14.1 |
| shared_prefix | 8809 | 6 | 6/6 | 0 | **392.2** | 993.2 | 19933.4 | 0.0% | 91.9 | 2605/2647 | 14.6 |
| shared_prefix | 7212 | 16 | 16/16 | 0 | **427.9** | 533.9 | 13789.7 | 0.0% | 100.3 | 5152/8345 | 14.2 |

### `qwen4_xb4_6x1_s8_balanced`
- topo=`6x1`, slots=`8`, mode=`balanced`, kv=`q8_0`, drafter=`auto`, ctx=`16384`, vram_max=`24.14 GiB`, faults=`0`
- env: `{'B70_PLE_CACHE_ROWS': '32768', 'B70_HOST_CACHE_MB': '128', 'B70_WIDE_SLOT_CTX': '16384'}`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| independent | 1854 | 1 | 2/2 | 0 | **56.7** | 85.7 | 549.1 | 0.0% | 13.3 | 3378/3647 | 15.1 |
| independent | 2072 | 6 | 6/6 | 0 | **277.4** | 574.9 | 2819.6 | 0.0% | 65.0 | 3709/4334 | 15.7 |
| independent | 1964 | 16 | 16/16 | 0 | **286.8** | 517.3 | 2680.2 | 0.0% | 67.2 | 9306/11430 | 37.1 |
| independent | 1928 | 32 | 31/32 | 1 | **305.1** | 590.7 | 2799.8 | 0.0% | 71.5 | 17485/20076 | 67.5 |
| independent | 1915 | 48 | 44/48 | 4 | **313.9** | 720.3 | 2818.1 | 0.0% | 73.6 | 24790/29090 | 98.8 |
| shared_prefix | 1636 | 1 | 2/2 | 0 | **63.7** | 97.7 | 583.9 | 0.0% | 14.9 | 2802/2818 | 14.2 |
| shared_prefix | 1672 | 6 | 6/6 | 0 | **362.2** | 1056.8 | 3451.1 | 0.0% | 84.9 | 2829/2903 | 13.9 |
| shared_prefix | 2240 | 16 | 16/16 | 0 | **271.8** | 556.2 | 2952.9 | 0.0% | 63.7 | 11389/12124 | 33.3 |
| shared_prefix | 1782 | 32 | 29/32 | 3 | **355.2** | 834.6 | 3127.1 | 0.0% | 83.4 | 15306/16260 | 55.4 |
| shared_prefix | 2210 | 48 | 42/48 | 6 | **312.6** | 1173.3 | 3263.7 | 0.0% | 73.3 | 27323/28389 | 77.5 |

### `qwen4_xb4_6x1_s8_balanced_8k`
- topo=`6x1`, slots=`8`, mode=`balanced`, kv=`q8_0`, drafter=`auto`, ctx=`16384`, vram_max=`24.46 GiB`, faults=`0`
- env: `{'B70_PLE_CACHE_ROWS': '32768', 'B70_HOST_CACHE_MB': '128', 'B70_WIDE_SLOT_CTX': '16384'}`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| shared_prefix | 8809 | 6 | 6/6 | 0 | **78.5** | 573.8 | 2944.0 | 0.0% | 18.4 | 17222/17924 | 17.7 |
| shared_prefix | 7212 | 16 | 16/16 | 0 | **87.9** | 220.9 | 2682.5 | 0.0% | 20.6 | 41990/42967 | 38.9 |
| shared_prefix | 7333 | 48 | 45/48 | 3 | **93.0** | 409.8 | 2845.0 | 0.0% | 21.8 | 109326/115524 | 107.4 |

### `qwen4_xb4_6x1_s8_lossless`
- topo=`6x1`, slots=`8`, mode=`lossless`, kv=`f16`, drafter=`auto`, ctx=`16384`, vram_max=`24.34 GiB`, faults=`0`
- env: `{'B70_PLE_CACHE_ROWS': '32768', 'B70_HOST_CACHE_MB': '128', 'B70_WIDE_SLOT_CTX': '16384'}`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| independent | 1854 | 1 | 2/2 | 0 | **57.1** | 86.4 | 555.0 | 0.0% | 13.4 | 3341/3596 | 14.8 |
| independent | 2072 | 6 | 6/6 | 0 | **271.7** | 555.5 | 2846.8 | 0.0% | 63.7 | 3671/4279 | 14.6 |
| independent | 1964 | 16 | 16/16 | 0 | **273.5** | 479.2 | 2580.0 | 0.0% | 64.1 | 9493/11921 | 35.8 |
| independent | 1958 | 32 | 28/32 | 4 | **298.1** | 597.5 | 2702.3 | 0.0% | 69.9 | 16576/19348 | 59.1 |
| independent | 1911 | 48 | 47/48 | 1 | **334.5** | 786.5 | 2902.4 | 0.0% | 78.4 | 27162/30164 | 142.7 |
| shared_prefix | 1636 | 1 | 2/2 | 0 | **62.2** | 94.2 | 574.0 | 0.0% | 14.6 | 2850/2886 | 14.3 |
| shared_prefix | 1672 | 6 | 6/6 | 0 | **363.8** | 1065.5 | 3447.5 | 0.0% | 85.2 | 2845/2910 | 14.9 |
| shared_prefix | 2240 | 16 | 16/16 | 0 | **273.2** | 549.6 | 2985.3 | 0.0% | 64.0 | 11271/11989 | 34.0 |
| shared_prefix | 1782 | 32 | 30/32 | 2 | **375.4** | 1191.3 | 3294.9 | 0.0% | 88.0 | 15199/16144 | 56.2 |
| shared_prefix | 2210 | 48 | 44/48 | 4 | **294.0** | 826.9 | 3059.9 | 0.0% | 68.9 | 27509/31638 | 79.5 |

### `qwen4_xb4_6x1_s8_lossless_8k`
- topo=`6x1`, slots=`8`, mode=`lossless`, kv=`f16`, drafter=`auto`, ctx=`16384`, vram_max=`25.00 GiB`, faults=`0`
- env: `{'B70_PLE_CACHE_ROWS': '32768', 'B70_HOST_CACHE_MB': '128', 'B70_WIDE_SLOT_CTX': '16384'}`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| shared_prefix | 8809 | 6 | 6/6 | 0 | **82.8** | 582.4 | 3098.0 | 0.0% | 19.4 | 16269/16992 | 17.3 |
| shared_prefix | 7212 | 16 | 16/16 | 0 | **92.1** | 239.0 | 2812.1 | 0.0% | 21.6 | 39963/40977 | 40.1 |
| shared_prefix | 7345 | 48 | 37/48 | 11 | **91.7** | 378.0 | 2809.7 | 0.0% | 21.5 | 83530/96106 | 85.8 |

### `qwen4_xb4_6x1_s8_speed`
- topo=`6x1`, slots=`8`, mode=`speed`, kv=`q8_0`, drafter=`auto`, ctx=`16384`, vram_max=`24.14 GiB`, faults=`0`
- env: `{'B70_PLE_CACHE_ROWS': '32768', 'B70_HOST_CACHE_MB': '128', 'B70_WIDE_SLOT_CTX': '16384'}`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| independent | 1854 | 1 | 2/2 | 0 | **56.7** | 85.8 | 549.5 | 0.0% | 13.3 | 3375/3641 | 15.1 |
| independent | 2072 | 6 | 6/6 | 0 | **277.2** | 574.8 | 2827.9 | 0.0% | 65.0 | 3685/4325 | 15.4 |
| independent | 1964 | 16 | 16/16 | 0 | **293.1** | 596.7 | 2767.6 | 0.0% | 68.7 | 9467/11023 | 36.4 |
| independent | 1935 | 32 | 28/32 | 4 | **314.9** | 681.3 | 2835.0 | 0.0% | 73.8 | 15631/18863 | 61.4 |
| independent | 1912 | 48 | 39/48 | 9 | **313.8** | 631.1 | 2817.6 | 0.0% | 73.6 | 22084/26247 | 77.6 |
| shared_prefix | 1636 | 1 | 2/2 | 0 | **63.9** | 98.3 | 585.4 | 0.0% | 15.0 | 2795/2824 | 14.0 |
| shared_prefix | 1672 | 6 | 6/6 | 0 | **361.1** | 1050.6 | 3442.8 | 0.0% | 84.6 | 2844/2908 | 13.9 |
| shared_prefix | 2240 | 16 | 16/16 | 0 | **271.7** | 550.0 | 2982.8 | 0.0% | 63.7 | 11711/12012 | 32.4 |
| shared_prefix | 1785 | 32 | 31/32 | 1 | **323.4** | 730.3 | 2835.2 | 0.0% | 75.9 | 15964/19160 | 59.0 |
| shared_prefix | 2210 | 48 | 39/48 | 9 | **292.9** | 767.3 | 3036.6 | 0.0% | 68.6 | 25532/28213 | 75.8 |

### `qwen4_xb4_6x1_s8_speed_8k`
- topo=`6x1`, slots=`8`, mode=`speed`, kv=`q8_0`, drafter=`auto`, ctx=`16384`, vram_max=`24.46 GiB`, faults=`0`
- env: `{'B70_PLE_CACHE_ROWS': '32768', 'B70_HOST_CACHE_MB': '128', 'B70_WIDE_SLOT_CTX': '16384'}`

| Workload | Prompt Avg | C | OK/Tot | Err | Agg Out | Steady Dec | Agg Prefill | Hit % | Completed requests/min | TTFT p50/p95 (ms) | ITL p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| shared_prefix | 8809 | 6 | 6/6 | 0 | **78.4** | 555.5 | 2940.0 | 0.0% | 18.4 | 17290/17934 | 17.9 |
| shared_prefix | 7212 | 16 | 16/16 | 0 | **88.1** | 219.5 | 2672.4 | 0.0% | 20.6 | 42056/42868 | 39.8 |
| shared_prefix | 7324 | 48 | 42/48 | 6 | **97.9** | 753.2 | 2982.1 | 0.0% | 22.9 | 99492/102416 | 105.0 |

