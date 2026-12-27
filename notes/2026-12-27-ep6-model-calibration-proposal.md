# Wave-44 EP6 cost-model calibration proposal (non-mutating study)

**Status:** study only. No files under `data/ideal-profiles/`, `data/inference-results/`, or `SHA256SUMS` were edited. All model variants were generated from read-only `data/ideal-profiles/ep6.mjs` into temporary modules under `/tmp` and evaluated by `/tmp/w44_ep6_model_check.mjs` (`node /tmp/w44_ep6_model_check.mjs` -> `/tmp/w44_ep6_model_check_results.json`).

**Replays evaluated (both committed EP6 replays, both modes, 11 `block_profile` stages):**
- Baseline pre-Wave-43: `data/inference-results/ep6/f72e2201115fce7e/` (`request.json`: `inputTokens=2048`, `outputTokens=32`, `prefillChunk=512`, `rowCone=true`, `steps=[[6,6]]*5+[[1,1]]`).
- Post-Wave-43: `data/inference-results/ep6/5505592143a60f83/` (same request shape and schedule).

**Harness verification:**
- Unmodified `before` variant reproduces every committed `*.gaps.json` `modelPrefillMs` / `modelVerifyMs` / `modelSingleMs` / `modeledMs` with **0.0000 ms max difference** on all 4 replay×mode pairs, and reconstructs `observedMs` from `source.json` `block_profile` medians with **0.0000 ms max difference**.
- Stage-sum conservation holds for every variant and every call: `ep6.mjs:339` (`sum(chunk.stages) ≈ serial`) passes inside `budget()` for all `sequenceBudget` calls, and our external `sum(c.stages) - c.serialUs` check stays below the 4-decimal `serialUs` rounding bound. `commit_src` and `router_top6` are unchanged by m2 (`4.1208` / `16.5307 ms` in Lossless before and after), confirming no cross-stage rate contamination.

**Sign conventions:**
- `gap (o−m) = observedMs − modeledMs`, identical to `gaps.json` `gapMs` and `stages.csv` `gap_ms`. Positive = model under-predicts observed timer; negative = model over-predicts.
- `signed (mod−obs) = modeledMs − observedMs = −gap`. Every stage in every variant has `obs > model` here, so `sumSigned(mod−obs)` is negative and equals `-sumAbs` throughout.

---

## 1. Grounding in current `ep6.mjs` formulas and the 4 proposed changes

`data/ideal-profiles/ep6.mjs` (line numbers against HEAD `9838533c08`, sha256 calculator pin in `gaps.json` `03fbd8fc...`):

- Roofline kernel: `work()` (`ep6.mjs:158-183`) computes per-rank `memory = bytes/(1000*rates.memoryGBs[r])` and `compute = flops/(1e6*rate)` (`rate` = `matrixTF` only when `useMatrix` is true at line 164, else `vectorTF`), takes `times[r] = max(memory, compute)` and `duration = max(times)`. For `parts` groups (`ep6.mjs:177-181`), `duration` is split across `part.split` entries proportional to `flops` (compute-bound) or `bytes` (memory-bound). Every allocation must go through `allocate`/`charge`/`local`/`move` so `stages` sums to `serial`.
- `vectorTF` from both replay `rates.json` files is `[17.0626, 22.2213, 22.2213, 22.2213, 22.2213, 22.2183]` TF/s (Card 0 probes ~23% lower FP32 vector rate than ranks 1–5). `matrixTF` is ~`181.0–183.3` TF/s, `memoryGBs` ~`565.7–567.6` GB/s, `peerGBs` = `16` GB/s, `hostGBs` = `28.65` GB/s.

### M1 — HC stream activation R/W bytes (`~33.4 GB` at `M=512`)
- **Current gap (`ep6.mjs:248-257`):** `hc_norm` charges only static `hc_*` weight bytes and their `2*elements*n` FLOPs (plus the split share of `attn_norm`/`ffn_norm` weight bytes via `tensorStage`, `ep6.mjs:118`). It charges zero FP32 activation `streams` (`[n, hc_mult=4, hidden=5120]`) read/write traffic. `deepseek41_hc_fast.hpp:42` caps single-pass `kMaxM = 159`, and at `M=512` one stream tensor is `512 × 20480 × 4 B = 41.943 MB` (`40 MiB`, larger than the 24 MiB L2), so the multi-pass fallback in `deepseek41_graph.hpp:8713-8798` spills full stream R/W to DRAM. Observed `hc_norm` is `104.1 ms` (Balanced) and `~128 ms` (Lossless) vs `8.282 ms` modeled.
- **Proposed formula:** for each executed non-draft target layer with `n >= 160`, add a `local('target-hc-act', i, r, streamBytes, 0, false)` term (new group mapped `'target-hc-act': 'hc_norm'` in `stageForGroup`) with **3 full stream R/W passes per layer**:
  `streamBytes = 3 × 2 × S = 6 * n * cfg.hc_mult * hidden * 4` bytes (3 `read S + write S` passes: attn collapse, FFN pre `post_combine_collapse` + write, FFN post-combine), priced at `rates.memoryGBs[r]` through the normal roofline. `n < 160` (verify `n=6`, plain `n=1`) is left to the existing weight/L2 path.
- **Result:** across the 4 cone-prefill chunks (`28 + 32 + 36 + 40 = 136` executed layer-chunks, all at `M=512`) this charges `136 × 251.658 MB = 34.2255 GB` (`31.875 GiB`, within 2.5% of the Scout's `~33.4 GB` estimate), adding **`+60.387 ms`** to `hc_norm` prefill (`modelPrefillMs` `6.599 -> 66.986 ms`, total `hc_norm` `8.2821 -> 68.6692 ms`, matching the Scout's `~65–70 ms` DRAM floor). `hc_norm` gap shrinks from `95.82 -> 35.43 ms` (base Bal), `95.70 -> 35.31 ms` (W43 Bal), `119.58 -> 59.19 ms` (base LL), `120.04 -> 59.66 ms` (W43 LL). The residual `~35 ms` Bal / `~59 ms` LL is unmodeled norm/elementwise kernels, multi-kernel launch serialization and L2 misses above ideal 567 GB/s DRAM efficiency.

### M2 — Exact 0-ULP FLOP/instr ceilings
- **Current gap (`ep6.mjs:165`, `ep6.mjs:251-257`, `ep6.mjs:262`):** Lossless uses `vectorTF` (~`22.22` TF/s = 2 FLOP/instr FMA peak) for non-EP6 Lossless groups and `mla_attn`, although exact `0-ULP` Lossless kernels execute separate instructions with lower FLOP/instr ceilings:
  - `Q8_0`: `1.0 FLOP/instr` (`4 instr / 2 MAC` = 4 FLOP/4 instr; `deepseek41_lossless_pf_fast.hpp:6,336-348`) -> scale `1.0/2.0 = 0.5` relative to `vectorTF`.
  - `Q6_K`: `1.6 FLOP/instr` (`5 instr / 4 MAC` = 8 FLOP/5 instr; `deepseek41_lossless_pf_fast.hpp:679-694`) -> scale `1.6/2.0 = 0.8`.
  - `Q5_K`: `1.33 FLOP/instr` (8 FLOP/6 instr; `deepseek41_lossless_pf_fast.hpp:554-575`) -> scale `1.33/2.0 = 0.665`.
  - Lossless MLA (`target-KV`, `Dsv41LosslessMlaH16V3Kernel` at `xe2_dsv41_lossless_mla_fast.hpp:1044-1048,1117`): compiled with `-ffp-contract=off` separate `mul` + `add` (`2 instr / 1 MAC` = `1.0 FLOP/instr`) -> scale `0.5`.
- **Proposed formula (Lossless only, `mode === 'lossless'`):**
  - Extend `job(r)` spec with optional `vscale` (multiplier on `vectorTF[r]`; `work()` uses `rate = vectorTF[r] * vscale`). For non-EP6 target `parts` groups compute per-tensor `vscale_t = fpi(type)/2.0` (`F32`/`BF16` stay `2.0/2.0 = 1.0`) and pass exact FLOP-weighted harmonic mean `vscale_group = fsum / sum(flops_t / vscale_t)`. Because `parts` runs on a single owner rank `r`, `fsum/(vectorTF[r]*vscale_group) == sum(flops_t/(vectorTF[r]*vscale_t))` **exactly**.
  - For `part.split` attribution (line 180-181), split compute-bound `duration` by `flops_t / vscale_t` (4th tuple element `p[3]`) rather than raw `flops_t`. This is essential: `shared-router` and `attention` groups mix `F32`/`BF16` tensors belonging to `router_top6`/`commit_src`/`hc_norm` with `Q8_0`/`Q5_K`/`Q6_K` tensors belonging to `shexp`/`qkv_proj`/`wo_ab`. Splitting by `flops/vscale` prevents slower-quant instruction time from leaking into `F32`/`BF16` stages (`commit_src` and `router_top6` stay bit-identical to baseline). Leave `target-experts` unchanged (`LlMoePfFastKernel` already uses `esx::fma`). Apply `vscale = 0.5` to `target-KV` in Lossless.
  - Leave `mode === 'balanced'` untouched (Balanced uses XMX `matrixTF` and non-lossless quantized paths).
- **Result (Lossless modeled totals):**
  - `wo_ab`: `538.28 -> 972.03 ms` (Scout floor `972 ms`).
  - `qkv_proj`: `364.46 -> 658.15 ms` (Scout floor `~664 ms`).
  - `shexp`: `251.67 -> 466.58 ms` (Scout floor `~467 ms`).
  - `handoff_engram`: `98.10 -> 114.79 ms` (Scout floor `~113 ms`).
  - `mla_attn`: `254.86 -> 509.71 ms` total, with `modelPrefillMs` = **`500.274 ms`** (Scout's `500.3 ms` exact `mul+add` floor to 0.03 ms; the extra `9.44 ms` vs uniform `500.3 ms` is `rates.vectorTF[0] = 17.0626` on Card 0 plus non-prefill terms).
  - Lossless MAE drops **40.2% / 42.0%** (`288.53 -> 172.69 ms` base, `275.75 -> 159.91 ms` W43 for all4; m2 alone gives `178.18` / `165.40 ms`).

### M3 — L2-resident KV traffic model when `ctx*1280 B <= 16 MiB` (Balanced)
- **Current gap (`ep6.mjs:258-262`):** `target-KV` charges `keys*cfg.head_dim*2*n` bytes at DRAM `rates.memoryGBs[r]` (~567 GB/s) on every chunk. At `P2048`, `keys` KV rows of `512` halfs plus index-K rows of `128` halfs cost `(512+128)*2 = 1280 B/token` of context cache (`2.62 MB` at `ctx=2048`, `2.66 MB` max at `ctx=2079`), fitting ~9× in the 24 MiB L2 (`playbook/hardware/intel-bmg-g31.md:41`) and `~6.3×` inside a conservative 16 MiB working-set budget. DRAM bandwidth `memory` time dominates `compute` in `work()` and inflates `mla_attn` model time.
- **Proposed formula:** when `mode === 'balanced'`, `!isDraft`, and `(context + n) * (cfg.head_dim + cfg.index_head_dim) * 2 <= 16 * 1024 * 1024` (`ctx*1280 <= 16 MiB`), keep `bytes = keys*cfg.head_dim*2*n` and `flops = 4*num_attention_heads*head_dim*keys*n` with `matrix=true` for chunk calls, but price memory at measured L2 read bandwidth `L2_READ_GBS = 7000` GB/s (`playbook/hardware/intel-bmg-g31.md:40` measured `64 KiB–16 MiB` L2 read plateau `6,901–7,150 GB/s`; optional `bwOverride` parameter on `local`/`work`, defaulting to `rates.memoryGBs[r]`). Above 16 MiB, revert to `memoryGBs[r]`.
- **Result:** Balanced `mla_attn` modeled drops **`73.844 -> 29.3725 ms`** (`modelPrefillMs` `72.467 -> 28.825 ms`, verify `1.333 -> 0.530 ms`, single `0.044 -> 0.018 ms`), landing directly on the Scout's `~28.9 ms` XMX floor. **Expected trade-off:** raw `mla_attn` gap widens from `+86.98` to `+131.45 ms` (`+86.87 -> +131.34 ms` W43) and standalone Balanced MAE rises `35.46 -> 39.50 ms` (base) / `46.59 -> 50.63 ms` (W43). That is not a regression in physics: it removes a fictitious DRAM-roofline term and exposes the real `RaggedH64Kernel` compute/SLM-occupancy shortfall (`128 KiB` SLM = 1 WG/Xe-core, 3 barriers per 32 keys, scattered gathers — Scout real-opportunity #4, est. `40–70 ms` recoverable). Lossless `mla_attn` KV bytes are left unchanged by M3 (M2 governs Lossless `mla_attn`).

### M4 — Balanced `Ep6TokenRows` 6,400 B/tok pull
- **Current gap (`ep6.mjs:279-283`):** `half` is true for target chunk calls in Balanced so `pull = hidden*2 = 10,240 B/tok` (FP16). Live Wave-28Z `Ep6TokenRows` (`dsv41_ep.hpp:2963`, `static constexpr size_t kRow = 6400, kHalfRow = ...`) exports INT8 rows and pulls `6,400 B/tok` on eligible rows (banner `ep_preexport_i8=1`, `tok_rows_512=1`).
- **Proposed formula:** for `chunk && mode === 'balanced' && !isDraft`, set `pull = 6400` instead of `hidden*2` in the existing `move(role+'-pull', ...)` (so `peerBytes`, `fabricBytes` and `counters.remoteExpertBytes` all update consistently through `move`). Keep `result` (`return` bytes, block 0 FP32) unchanged.
- **Result:** `target-pull` link group modeled drops **`130.5626 -> 82.9258 ms` (`−47.6368 ms`, matching Scout's `130.6 ms` before and `~49 ms` saving)** and `ep_moe` modeled drops `440.3978 -> 392.7609 ms` (`modelPrefillMs` `409.09 -> 362.29 ms`). Raw `ep_moe` gap increases (`+78.43 -> +126.07 ms` base Bal; `+149.41 -> +197.04 ms` W43 Bal — note the W43 replay also carries the `cev.wait_and_throw()` profiler stall being fixed in Track B2). The remaining real Balanced `ep_moe` budget is dominated by `target-experts` (`175.64 ms`), `target-return` (`134.19 ms` at ideal 16 GB/s — measured combine achieves `26.4 GB/s` PCIe near-roofline, see Design Scout) and unmodeled rank skew (line 277 assumes uniform cyclic hits).

---

## 2. Per-stage results on both replays and both modes

Each table gives observed time, baseline modeled time and signed gap `o−m`, each individual improvement's modeled time (`m1`..`m4` toggled alone), and the combined `all4` modeled time and signed gap `o−m`. Full JSON: `/tmp/w44_ep6_model_check_results.json`.

### f72e2201115fce7e · lossless

| stage | obs ms | before model | before gap (o−m) | m1 model | m2 model | m3 model | m4 model | all4 model | all4 gap (o−m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| handoff_engram | 208.2810 | 98.0998 | 110.1812 | 98.0998 | 114.7873 | 98.0998 | 98.0998 | 114.7873 | 93.4937 |
| hc_norm | 127.8600 | 8.2821 | 119.5779 | 68.6692 | 8.2821 | 8.2821 | 8.2821 | 68.6692 | 59.1908 |
| qkv_proj | 882.0120 | 364.4601 | 517.5519 | 364.4601 | 658.1475 | 364.4601 | 364.4601 | 658.1475 | 223.8645 |
| commit_src | 19.0880 | 4.1208 | 14.9672 | 4.1208 | 4.1208 | 4.1208 | 4.1208 | 4.1208 | 14.9672 |
| select_topk | 73.8540 | 14.7905 | 59.0635 | 14.7905 | 14.7905 | 14.7905 | 14.7905 | 14.7905 | 59.0635 |
| mla_attn | 883.8530 | 254.8575 | 628.9955 | 254.8575 | 509.7149 | 254.8575 | 254.8575 | 509.7149 | 374.1381 |
| wo_ab | 1246.4230 | 538.2750 | 708.1480 | 538.2750 | 972.0287 | 538.2750 | 538.2750 | 972.0287 | 274.3943 |
| router_top6 | 70.7450 | 16.5307 | 54.2143 | 16.5307 | 16.5307 | 16.5307 | 16.5307 | 16.5307 | 54.2143 |
| shexp | 565.6330 | 251.6687 | 313.9643 | 251.6687 | 466.5788 | 251.6687 | 251.6687 | 466.5788 | 99.0542 |
| ep_moe | 1470.0290 | 826.3256 | 643.7034 | 826.3256 | 826.3256 | 826.3256 | 826.3256 | 826.3256 | 643.7034 |
| head | 10.1820 | 6.7182 | 3.4638 | 6.7182 | 6.7182 | 6.7182 | 6.7182 | 6.7182 | 3.4638 |

### f72e2201115fce7e · balanced

| stage | obs ms | before model | before gap (o−m) | m1 model | m2 model | m3 model | m4 model | all4 model | all4 gap (o−m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| handoff_engram | 50.1270 | 38.4108 | 11.7162 | 38.4108 | 38.4108 | 38.4108 | 38.4108 | 38.4108 | 11.7162 |
| hc_norm | 104.1030 | 8.2821 | 95.8209 | 68.6692 | 8.2821 | 8.2821 | 8.2821 | 68.6692 | 35.4338 |
| qkv_proj | 82.1350 | 60.3319 | 21.8031 | 60.3319 | 60.3319 | 60.3319 | 60.3319 | 60.3319 | 21.8031 |
| commit_src | 6.2900 | 0.8129 | 5.4771 | 0.8129 | 0.8129 | 0.8129 | 0.8129 | 0.8129 | 5.4771 |
| select_topk | 13.5890 | 8.8001 | 4.7889 | 8.8001 | 8.8001 | 8.8001 | 8.8001 | 8.8001 | 4.7889 |
| mla_attn | 160.8240 | 73.8440 | 86.9800 | 73.8440 | 73.8440 | 29.3725 | 73.8440 | 29.3725 | 131.4515 |
| wo_ab | 120.2470 | 89.1011 | 31.1459 | 89.1011 | 89.1011 | 89.1011 | 89.1011 | 89.1011 | 31.1459 |
| router_top6 | 25.5000 | 4.8335 | 20.6665 | 4.8335 | 4.8335 | 4.8335 | 4.8335 | 4.8335 | 20.6665 |
| shexp | 73.1910 | 41.1184 | 32.0726 | 41.1184 | 41.1184 | 41.1184 | 41.1184 | 41.1184 | 32.0726 |
| ep_moe | 518.8260 | 440.3978 | 78.4282 | 440.3978 | 440.3978 | 440.3978 | 392.7609 | 392.7609 | 126.0651 |
| head | 7.8590 | 6.7182 | 1.1408 | 6.7182 | 6.7182 | 6.7182 | 6.7182 | 6.7182 | 1.1408 |

### 5505592143a60f83 · lossless

| stage | obs ms | before model | before gap (o−m) | m1 model | m2 model | m3 model | m4 model | all4 model | all4 gap (o−m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| handoff_engram | 155.1610 | 98.0998 | 57.0612 | 98.0998 | 114.7873 | 98.0998 | 98.0998 | 114.7873 | 40.3737 |
| hc_norm | 128.3250 | 8.2821 | 120.0429 | 68.6692 | 8.2821 | 8.2821 | 8.2821 | 68.6692 | 59.6558 |
| qkv_proj | 803.6190 | 364.4601 | 439.1589 | 364.4601 | 658.1475 | 364.4601 | 364.4601 | 658.1475 | 145.4715 |
| commit_src | 19.1270 | 4.1208 | 15.0062 | 4.1208 | 4.1208 | 4.1208 | 4.1208 | 4.1208 | 15.0062 |
| select_topk | 75.0080 | 14.7905 | 60.2175 | 14.7905 | 14.7905 | 14.7905 | 14.7905 | 14.7905 | 60.2175 |
| mla_attn | 880.3350 | 254.8575 | 625.4775 | 254.8575 | 509.7149 | 254.8575 | 254.8575 | 509.7149 | 370.6201 |
| wo_ab | 1144.8360 | 538.2750 | 606.5610 | 538.2750 | 972.0287 | 538.2750 | 538.2750 | 972.0287 | 172.8073 |
| router_top6 | 70.2390 | 16.5307 | 53.7083 | 16.5307 | 16.5307 | 16.5307 | 16.5307 | 16.5307 | 53.7083 |
| shexp | 587.7630 | 251.6687 | 336.0943 | 251.6687 | 466.5788 | 251.6687 | 251.6687 | 466.5788 | 121.1842 |
| ep_moe | 1542.7820 | 826.3256 | 716.4564 | 826.3256 | 826.3256 | 826.3256 | 826.3256 | 826.3256 | 716.4564 |
| head | 10.2330 | 6.7182 | 3.5148 | 6.7182 | 6.7182 | 6.7182 | 6.7182 | 6.7182 | 3.5148 |

### 5505592143a60f83 · balanced

| stage | obs ms | before model | before gap (o−m) | m1 model | m2 model | m3 model | m4 model | all4 model | all4 gap (o−m) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| handoff_engram | 48.2990 | 38.4108 | 9.8882 | 38.4108 | 38.4108 | 38.4108 | 38.4108 | 38.4108 | 9.8882 |
| hc_norm | 103.9840 | 8.2821 | 95.7019 | 68.6692 | 8.2821 | 8.2821 | 8.2821 | 68.6692 | 35.3148 |
| qkv_proj | 81.9190 | 60.3319 | 21.5871 | 60.3319 | 60.3319 | 60.3319 | 60.3319 | 60.3319 | 21.5871 |
| commit_src | 6.1600 | 0.8129 | 5.3471 | 0.8129 | 0.8129 | 0.8129 | 0.8129 | 0.8129 | 5.3471 |
| select_topk | 13.7110 | 8.8001 | 4.9109 | 8.8001 | 8.8001 | 8.8001 | 8.8001 | 8.8001 | 4.9109 |
| mla_attn | 160.7140 | 73.8440 | 86.8700 | 73.8440 | 73.8440 | 29.3725 | 73.8440 | 29.3725 | 131.3415 |
| wo_ab | 121.3820 | 89.1011 | 32.2809 | 89.1011 | 89.1011 | 89.1011 | 89.1011 | 89.1011 | 32.2809 |
| router_top6 | 25.3730 | 4.8335 | 20.5395 | 4.8335 | 4.8335 | 4.8335 | 4.8335 | 4.8335 | 20.5395 |
| shexp | 125.8910 | 41.1184 | 84.7726 | 41.1184 | 41.1184 | 41.1184 | 41.1184 | 41.1184 | 84.7726 |
| ep_moe | 589.8030 | 440.3978 | 149.4052 | 440.3978 | 440.3978 | 440.3978 | 392.7609 | 392.7609 | 197.0421 |
| head | 7.8560 | 6.7182 | 1.1378 | 6.7182 | 6.7182 | 6.7182 | 6.7182 | 6.7182 | 1.1378 |

## 3. Summary metrics per variant (all 4 replay×mode combinations)

| replay | mode | variant | MAE (ms) | sum abs gap (ms) | sum signed (mod−obs) ms | modeled stage sum (ms) |
|---|---|---|---:|---:|---:|---:|
| f72e2201115fce7e | lossless | before | 288.5301 | 3173.8310 | -3173.8310 | 2384.1290 |
| f72e2201115fce7e | lossless | m1_hc_streams | 283.0404 | 3113.4439 | -3113.4439 | 2444.5161 |
| f72e2201115fce7e | lossless | m2_flop_instr | 178.1759 | 1959.9349 | -1959.9349 | 3598.0251 |
| f72e2201115fce7e | lossless | m3_l2_kv | 288.5301 | 3173.8310 | -3173.8310 | 2384.1290 |
| f72e2201115fce7e | lossless | m4_pull_6400 | 288.5301 | 3173.8310 | -3173.8310 | 2384.1290 |
| f72e2201115fce7e | lossless | all4 | 172.6862 | 1899.5478 | -1899.5478 | 3658.4122 |
| f72e2201115fce7e | balanced | before | 35.4582 | 390.0402 | -390.0402 | 772.6508 |
| f72e2201115fce7e | balanced | m1_hc_streams | 29.9685 | 329.6531 | -329.6531 | 833.0379 |
| f72e2201115fce7e | balanced | m2_flop_instr | 35.4582 | 390.0402 | -390.0402 | 772.6508 |
| f72e2201115fce7e | balanced | m3_l2_kv | 39.5011 | 434.5117 | -434.5117 | 728.1793 |
| f72e2201115fce7e | balanced | m4_pull_6400 | 39.7888 | 437.6771 | -437.6771 | 725.0139 |
| f72e2201115fce7e | balanced | all4 | 38.3420 | 421.7615 | -421.7615 | 740.9295 |
| 5505592143a60f83 | lossless | before | 275.7545 | 3033.2990 | -3033.2990 | 2384.1290 |
| 5505592143a60f83 | lossless | m1_hc_streams | 270.2647 | 2972.9119 | -2972.9119 | 2444.5161 |
| 5505592143a60f83 | lossless | m2_flop_instr | 165.4003 | 1819.4029 | -1819.4029 | 3598.0251 |
| 5505592143a60f83 | lossless | m3_l2_kv | 275.7545 | 3033.2990 | -3033.2990 | 2384.1290 |
| 5505592143a60f83 | lossless | m4_pull_6400 | 275.7545 | 3033.2990 | -3033.2990 | 2384.1290 |
| 5505592143a60f83 | lossless | all4 | 159.9105 | 1759.0158 | -1759.0158 | 3658.4122 |
| 5505592143a60f83 | balanced | before | 46.5856 | 512.4412 | -512.4412 | 772.6508 |
| 5505592143a60f83 | balanced | m1_hc_streams | 41.0958 | 452.0541 | -452.0541 | 833.0379 |
| 5505592143a60f83 | balanced | m2_flop_instr | 46.5856 | 512.4412 | -512.4412 | 772.6508 |
| 5505592143a60f83 | balanced | m3_l2_kv | 50.6284 | 556.9127 | -556.9127 | 728.1793 |
| 5505592143a60f83 | balanced | m4_pull_6400 | 50.9162 | 560.0781 | -560.0781 | 725.0139 |
| 5505592143a60f83 | balanced | all4 | 49.4693 | 544.1625 | -544.1625 | 740.9295 |

---

## 4. Concrete landing proposal (when mutating `ep6.mjs` is authorized later)

1. **Keep default `ep6.mjs` behavior and `systemFiles()` byte-identical** so `node data/ideal-profiles/ep6.mjs check` and every committed `profile.json` `inputsSha256`/`ratesSha256` pin and `data/ideal-profiles/SHA256SUMS` remain valid. Do not add keys to `rates.json` (blocked by `checkRates` at `ep6.mjs:77`) and do not silently recompute frozen replays.
2. **Version the calibrated model behind an explicit opt-in calibration argument:**
   - Add an optional trailing `calibration = null` parameter to `budget()`, `sequenceBudget(rates, request, withStages=false, onCall=null, calibration=null)` and `stageGaps(rates, request, diag, log, calibration=null)`; `calibration = { name: 'physical-v1', l2ReadGBs: 7000, hcStreamRwPasses: 3, l2BudgetBytes: 16*1024*1024, pullRowBytes: 6400 }`.
   - Add a CLI mode `gaps-cal` (or `--calibration physical-v1` flag on `gaps`/`sequence`/`detail`) in `ep6.mjs:541-588` that passes this calibration object through and records `calibration` name + formula version in the output `gaps.json` schema extension (new filename `*.gaps-cal.json` rather than overwriting committed `*.gaps.json`).
3. **Plumb through `feedback.py` as a side-by-side comparison:** `feedback.py:155-164` (`model()` runs `node ep6.mjs detail` and `gaps`) and `feedback.py:compare` can additionally emit `stages_calibrated.csv` alongside `stages.csv` for new replays, keeping the historical `stages.csv` and `reference.py verify` / `feedback.py check` replay gates intact until maintainers choose to promote `physical-v1` to default (which would then require regenerating `profile.json` and updating `SHA256SUMS` in the same commit).
4. **Recommended scope:** all 4 items are physically sound and belong together in `physical-v1`:
   - M1 and M2 directly cut real phantom gaps (`hc_norm` `~96 -> ~35 ms` gap in Balanced; Lossless MAE `−40% to −42%`) and land modeled floors on measured silicon ceilings (`wo_ab` 972 ms, `qkv_proj` 658 ms, `shexp` 467 ms, `mla_attn` prefill 500.27 ms).
   - M3 and M4 should be adopted **even though their raw stage MAE rises**: they remove false wire/DRAM bottlenecks so stage gaps point at the true remaining levers (`RaggedH64Kernel` SLM occupancy/barriers in Balanced `mla_attn`; expert math, PCIe return wire and rank skew in Balanced `ep_moe`).
5. **Follow-up model refinements (not in these 4, document as open gaps):**
   - `ep_moe` rank skew: line 277's ideal cyclic hit assignment models `512` hits/rank uniformly; real Zipf routing skew inflates `target-experts` and last-rank waits (Track B2 per-rank hit/wait logging will supply measured hit histograms for a skew-weighted scenario).
   - Lossless `target-return` link model: `peerGBs = 16` GB/s idealizes return bandwidth; W43 measured Lossless combine ~`16.95 GB/s` effective remote read vs Balanced `26.4 GB/s` (`direct_combine` scalar FP32 vs block `group_load` — the Track B1 lever).
   - Card 0 `vectorTF = 17.06 TF/s` anomaly: already present in both replays' `rates.json`; M2 preserves it per-rank (so `mla_attn` total is `509.71 ms` while prefill alone is `500.27 ms`). Verify Card 0 vector throughput hardware/driver health before re-rating.
