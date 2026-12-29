# Wave-67 — `#716` LiquidAI 328M DSpark Vectorized/Tiled Kernel Pass on `LFM2.5-24B-A2B Q8_0` (`1×` B70 Card 4)

- **Date:** 2026-12-29 (UTC)
- **models:** `opus=W67 kimi=W67 astra=W67 carbon=W67`
- **playbook:** `intel-bmg-g31 / zero-subgroup-ops / zero-getenv / 0-ULP-lossless`
- **Base commit:** `112315301ea315dfce3d1f13b41a7833f9788c2a`
- **Binary SHA-256 (`arcane/build/b70_engine` & `~/.local/bin/b70_engine`):** `9acd88c3cd3907b720d5bb5dfddde05a1896c60a9328f2e97e84e29cf30af319`
- **License (`lfm1.0`):** LiquidAI Open License v1.0 — personal research and evaluation use only; NOT unrestricted/OSI OSS. Weights are never redistributed.
- **Faults:** `TOTAL_NEW_GPU_FAULTS=0` across standalone oracle, `B70_PROF=1`, and all live ABBA runs.

## Summary

Replaced Wave-66's per-row F16 weight reloads, ungrouped draft attention (`28×` redundant KV loads at `P16K`), and `32,000`-WG scalar `MarkovTile` with RetryManager-safe (zero subgroup ops, zero `getenv()`):
- **Multi-row vectorized `Gpu::linear`** (`Linear<M, Wide>`): 8 output channels, single-pass draft rows (`S7`: `14,560 B` SLM), 8-row commit tiles (`18,720 B` max SLM), aligned 16 B loads with scalar fallbacks, preserving CPU reduction order.
- **KV-head-grouped `Gpu::attention`** (`AttentionTile<FixedRows>`): shared KV across all queries, 128-token splits, reusable 32-token staging slab (`23,904 B` SLM at `S7`, `28,320 B` max), `28×` lower logical prefix KV reads at `P16K`.
- **SLM-cached vectorized `Gpu::propose`**: `MarkovTile` `32` tokens/WG (`32,000 → 4,000` WGs/step, `2,304 B` SLM), cached FP32 `w1[prev]`, vectorized `w2`/`Confidence`, 3-barrier `Argmax`, preserving tie-breaking and nonfinite poisoning.
- **Track C harness (`bench_lfm25_dspark_abba.py`)**: `p_min` banner/stats parsing, `prefill_tok_s` + `p_min` + `VRAM GiB` Markdown summary columns, tightened `--specs` (`1..7`), `199/199` `--self-test`.
- **Track B scout (Claude Opus 5.6, read-only)**: identified follow-up zero-kernel `rows=M` grouped `Exact` verify attention (`lfm3_graph.hpp:1797-1799`, ~`40 ms` at `P16K`), Balanced+DSpark FA2 prefill gate (`lfm3_graph.hpp:2131-2134`, ~`7.2 s` at `P16K`), and `moe_ffn` `M=8` uniform DRAM floor (`16.17 ms` vs `19.26 ms`).

## Standalone Card-4 Oracle & Microbenchmark (`--gguf --bench`)

- `.ze_info`: `2` images, `24` kernels, **`0` spills / `0` private / `0` thread_buffer**, `DMESG_FAULT_DIFF=0`.
- Parity: primitive (`linear`, `attention`, `Markov`, `confidence`, `StoreKV`), bit-exact synthetic, dense synthetic, real GGUF — **ALL PASS**.
- Carbon Pro audit: **`PASS` (`P0: 0 | P1: 0 | P2: 2`)**.
- Warm median ms (`5` layers, `warmup=3`, `reps=20`, synthetic embeddings/logits, target `lm_head` excluded):
  - `commit_256_ms`: **`11.70 ms`** (`linear_commit_256_ms`: `11.61 ms`)
  - `draft_s7_2k_ms`: **`3.58 ms`** (`linear`: `2.24 ms`, `propose`: `1.05 ms`, `attention_2k`: `0.39 ms`)
  - `draft_s7_16k_ms`: **`5.72 ms`** (`attention_16k`: `2.53 ms`)

## Unified `b70_engine` `.ze_info --baseline` & Live `B70_PROF=1`

- `.ze_info --baseline`: `images=71, kernels=6411, spills=6 (+0), private=19 (+0), thread_buffer=31 (+0), new_or_changed=[]`.
- Live Card-4 `B70_PROF=1` (Lossless `spec=7`, `34` steps, `127` tok, `AL=3.74`):
  - **`dspark_draft`: `8.547 → 4.540 ms/step`** (**`1.88×` faster**, includes target `lm_head` delta).
  - **Step wall: `34.626 → 30.741 ms/step`** (**`-11.2%`**).
  - `moe_ffn`: `19.354 ms`, `shortconv`: `2.110 ms`, `lm_head`: `1.126 ms`, `attention`: `1.012 ms`, `dspark_commit`: `0.586 ms`, `moe_router`: `0.532 ms`, `dense_ffn`: `0.453 ms`.

## Live Card-4 ABBA (`0000:a3:00.0`, `--kv f16`, greedy `temp=0`, `--ctx 20480`, `TOTAL_NEW_GPU_FAULTS=0`)

| Workload | Mode | Candidate | `p_min` | Prefill A → B (`tok/s`) | Decode A → B (`tok/s`) | Speedup vs Target | vs Wave-66 | `AL` | Exact | VRAM (`GiB`) |
|---|---|---|---:|---:|---:|---:|---:|---:|---|---:|
| `P2048` 5-prompt | lossless | `dspark_s4_pmin0` | `0.00` | `734.4 → 707.4` | `143.95 → 155.03` | **`1.0770×`** | — | `3.587` | `True` | `24.65` |
| `P2048` 5-prompt | lossless | `dspark_s5_pmin0` | `0.00` | `733.4 → 706.8` | `143.90 → 152.30` | **`1.0584×`** | — | `3.843` | `True` | `24.65` |
| `P2048` 5-prompt | lossless | `dspark_s7_pmin0` | `0.00` | `732.6 → 706.7` | `143.94 → 156.30` | **`1.0859×`** | **`+18.2%`** | `4.534` | `True` | `24.65` |
| `P2048` 5-prompt | lossless | **`dspark_s7_pmin0.35`** | **`0.35`** | `733.0 → 706.7` | `143.93 → 165.51` | **`1.1499×`** | **`+25.2%`** | `4.410` | `True` | `24.65` |
| `P2048` 5-prompt | balanced | `dspark_s7_pmin0` | `0.00` | `753.8 → 706.6` | `147.89 → 152.29` | **`1.0298×`** | **`+17.4%`** | `4.368` | `False` (non-bit-exact allowed) | `24.65` |
| `P16K` `code` | lossless | `dspark_s7_pmin0` | `0.00` | `563.4 → 538.9` | `88.74 → 59.39` | `0.6693×` | **`+23.0%`** | `3.969` | `True` | `24.65` |
| `P16K` `code` | balanced | `dspark_s7_pmin0` | `0.00` | `749.8 → 538.9` | `116.97 → 59.36` | `0.5075×` | **`+21.3%`** | `3.969` | `True` | `24.65` |

## CPU & Hygiene Verification

- `test_lfm3_dspark_cpu` (ASan+UBSan+LSan, `detect_leaks=1`): **`71,089`** (real GGUF) / **`70,876`** (`--skip-gguf`) checks PASS (`0` leaks).
- `test_lfm3_shortconv_and_dense_safety`: **PASS** (`0-ULP`).
- `bench_lfm25_dspark_abba.py --self-test`: **`199/199` PASS**.
- `arcane_kernel_gate.py env-check --strict-allowlist`: **`ok: true` (`89/0/0`)**.
- `arcane_kernel_gate.py env-check --no-allowlist lfm3_dspark_{core,}.hpp`: **`ok: true` (`2/0/0`)**.
- `tools/check-doc-links.py`: `480` docs, **`0` broken**.

`#716` stays **OPEN** for follow-up zero-kernel grouped `Exact` verify attention (`lfm3_graph.hpp:1797-1799`) and Balanced+DSpark FA2 prefill (`lfm3_graph.hpp:2131-2134`) after the IKC roadmap pivot.
