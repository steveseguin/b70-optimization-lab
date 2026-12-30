# Issue #652 Stage 1 — Static Screen & 0-ULP Host Reference Proof for Paired-Row Shared FP16 KV Loads in `xe2_gqa_splitk.hpp`

- **Date (UTC):** `2026-12-30`
- **Audited files (read-only; ZERO GPU kernel edits in Stage 1):** [xe2_gqa_splitk.hpp](../arcane/include/kernels/attention/xe2_gqa_splitk.hpp), [xe2_ops.hpp](../arcane/include/kernels/norm_hc/xe2_ops.hpp), [qwen35_graph.hpp](../arcane/src/models/qwen35_graph.hpp), [qwen35_mtp.hpp](../arcane/src/models/qwen35_mtp.hpp), [kernel_plan_types.hpp](../arcane/include/runtime/kernel_plan_types.hpp)
- **Stage 1 Host 0-ULP Proof Gate:** [test_gqa_splitk_shared_kv_652_cpu.cpp](../arcane/tests/test_gqa_splitk_shared_kv_652_cpu.cpp)
- **Verdict:** **GO for Stage 2 GPU prototype (strictly scoped to FP16 KV `Q8_KV=false`, `HD ∈ {128, 256}`, `M ∈ {2, 3, 4}`, subject to IKC `intel-zebin` 0-spill & live B70 ABBA verification!)**

## 1. Live Qwen3.5-4B / Qwen3.8-27B Split-K Verify Dispatch Map

Tracing the exact live dispatch path from model graphs into `launch_gqa_attn_impl<false>` ([xe2_ops.hpp:2686-2759](../arcane/include/kernels/norm_hc/xe2_ops.hpp#L2686-L2759)):

1. **Workspace reservation:**
   - Main graph ([qwen35_graph.hpp:1679-1680](../arcane/src/models/qwen35_graph.hpp#L1679-L1680)): reserves `rk.gqa_splitk_ws` for `max_m = 8`, `max_ctx`, `h_local`, `cfg.head_dim`.
   - Official MTP drafter ([qwen35_mtp.hpp:336-337](../arcane/src/models/qwen35_mtp.hpp#L336-L337)): reserves `gqa_splitk_ws` for `max_m = 8`, `t.max_ctx`, `t.n_heads`, `t.head_dim`.
2. **Call sites (`split_scratch = nullptr`, `splitk_ws = &gqa_splitk_ws`, `swa_window = 0`):**
   - Full-attention layers in [qwen35_graph.hpp:2612-2618](../arcane/src/models/qwen35_graph.hpp#L2612-L2618) (`!q8_kv` FP16 KV path and `q8_kv` Q8 KV path).
   - MTP drafter attention block in [qwen35_mtp.hpp:476-478](../arcane/src/models/qwen35_mtp.hpp#L476-L478) (FP16 KV path).
3. **Why `M = 2..4` verify hits `GqaSplitKPartKernel<false, 256>` directly on BOTH models:**
   - XMX FlashAttention (`xe2_ops.hpp:2700`) requires `M >= 32` → **bypassed** for `M = 1..8`.
   - HD256 FlashDecode (`xe2_ops.hpp:2720-2723`) requires `((n_heads / n_kv_heads) % 4) == 0` AND `(split_scratch != nullptr || plan.family_rows(M) * (n_heads / 4) >= 32)` where `family_rows(M) = (verify && M > 1) ? 1 : M` ([kernel_plan_types.hpp:122](../arcane/include/runtime/kernel_plan_types.hpp#L122)):
     - **Qwen3.8-27B** (`n_heads = 24, n_kv_heads = 4, head_dim = 256`, [qwen35_graph.hpp:968](../arcane/src/models/qwen35_graph.hpp#L968); TP1 `h_local=24, kv_local=4` or TP2 `h_local=12, kv_local=2` → `gqa_ratio = 6`): `6 % 4 == 2 != 0` → FlashDecode **never taken**; routes directly to `launch_gqa_splitk_if_applicable<false>` for all `M ∈ [1, 8]` with `pos0 + 1 >= 128`.
     - **Qwen3.5-4B** (`n_heads = 16, n_kv_heads = 4, head_dim = 256` → `gqa_ratio = 4`, `n_heads / 4 = 4`): callers pass `split_scratch = nullptr` (only `&gqa_splitk_ws`), and `family_rows(M) * 4 <= 16 < 32` for all `M ∈ [1, 4]` (and `= 4` under `verify = true`) → FlashDecode **not taken**; routes directly to `launch_gqa_splitk_if_applicable<false>`!
   - **128-key straddle guard (`xe2_ops.hpp:2729-2745`):** when `gqa_splitk_straddles_128(pos0, M, swa_window)` is true (e.g., `pos0 = 126, M = 4` covering `row_len ∈ {127, 128, 129, 130}`), `launch_gqa_attn_impl` already decomposes into `M = 1` launches so Split-K only receives batches where **every** row has `row_len >= 128`.

## 2. Exact Split-Count Boundaries (`gqa_splitk_row_splits`)

From [xe2_gqa_splitk.hpp:21-38](../arcane/include/kernels/attention/xe2_gqa_splitk.hpp#L21-L38) (`kGqaSplitkMaxSplits = 32`, `kGqaSplitkMinKeys = 64`, `kGqaSplitkNsg = 8`, `kGqaSplitkRowCapFloats = 2,097,152`):

| Model / Lane | `h_local` | `kv_local` | `HD` | `head_groups` | Cap `max_splits` (`ceil(128/hg)` capped at 32) | Split-Bucket Transition Lengths (`row_len`) | `row_splits` @ `128 / 129 / 4096 / 32768` |
|---|---:|---:|---:|---:|---:|---|---:|
| **Qwen3.5-4B (TP1)** | `16` | `4` | `256` | `2` | **`32`** | `128 (2), 192 (3), 256 (4), ..., 2048 (32)` | `2 / 2 / 32 / 32` |
| **Qwen3.8-27B (TP1)** | `24` | `4` | `256` | `3` | **`32`** (`ceil(128/3)=43 → 32`) | `128 (2), 192 (3), 256 (4), ..., 2048 (32)` | `2 / 2 / 32 / 32` |
| **Qwen3.8-27B (TP2)** | `12` | `2` | `256` | `2` | **`32`** | `128 (2), 192 (3), 256 (4), ..., 2048 (32)` | `2 / 2 / 32 / 32` |
| **Generic `HD=128` (`nh=16`)** | `16` | `4` | `128` | `2` | **`32`** | `128 (2), 192 (3), ..., 2048 (32)` | `2 / 2 / 32 / 32` |

Notice that at any multiple of `kGqaSplitkMinKeys = 64` below `2048` (e.g., `pos0 = 190, M = 4` → `row_len ∈ {191, 192, 193, 194}`), adjacent verify rows have **different** `row_splits` (`2` vs `3`) and **different** `row_block = ceil(row_len / row_splits)` (`96` vs `64`), while `launch_gqa_splitk_hd` launches `max_splits = gqa_splitk_row_splits(last, n_heads, HD)`. Any shared-KV pairing MUST preserve each row's exact per-row `(row_splits_m, row_block_m, k0_m, k1_m)` to keep 0-ULP M-invariance!

## 3. Union-Span Shared FP16 KV Load Math & 0-ULP Invariance

For a pair of adjacent same-slot verify rows `(m0 = 2p, m1 = 2p + 1)` (with an unpaired odd tail `m0 = M - 1` when `M` is odd) processing head `h` (shared KV head `kvh = h / gqa_ratio`) and split `sp ∈ [0, max_splits)`:

1. Compute each row's exact unmodified bounds:
   - `end_r = pos0 + m_r + 1`, `start_r = (swa_window > 0 && end_r > swa_window) ? end_r - swa_window : 0`, `row_len_r = end_r - start_r`
   - `row_splits_r = gqa_splitk_row_splits(row_len_r, n_heads, HD)`, `row_block_r = ceil(row_len_r / row_splits_r)`
   - `k0_r = start_r + sp * row_block_r`, `k1_r = (sp < row_splits_r) ? min(end_r, k0_r + row_block_r) : k0_r`
   - `active_r = (k0_r < k1_r)`
2. Form the union span `[u0, u1)`:
   - If `!active_0 && !active_1`: both rows write exact empty-split sentinel (`part_ms = {-1e38f, 0.0f}`, `part_o = 0.0f`) and return.
   - Otherwise `u0 = (active_0 && active_1) ? min(k0_0, k0_1) : (active_0 ? k0_0 : k0_1)` and `u1 = (active_0 && active_1) ? max(k1_0, k1_1) : (active_0 ? k1_0 : k1_1)`.
3. Loop `t` from `u0` to `u1 - 1`:
   - `in0 = active_0 && (t >= k0_0) && (t < k1_0)`
   - `in1 = active_1 && (t >= k0_1) && (t < k1_1)`
   - If `!in0 && !in1`: skip `t` without issuing any KV load (handles disjoint intervals at split-bucket transitions without reading unowned memory!).
   - Otherwise: **load FP16 `K[t, kvh]` and `V[t, kvh]` ONCE** into subgroup registers, and execute row `m0`'s exact FP32 dot + 16-lane `reduce_over_group` + online softmax update **iff `in0`**, and row `m1`'s exact FP32 dot + 16-lane `reduce_over_group` + online softmax update **iff `in1`**.
4. **Why output is bit-for-bit 0-ULP identical (`memcmp == 0`):**
   - Each row processes the **exact same keys `t ∈ [k0_r, k1_r)` in the exact same ascending order**, with identical FP16→FP32 promotion, identical lane-wise dot accumulation, identical subgroup reduction, identical `max_s / alpha / beta / sum_e / acc` FP32 arithmetic, and identical `GqaSplitKMergeKernel<HD>` pass!
   - Neither row ever reads past its own causal bound `end_r` (or before `start_r` under SWA); future keys `t >= pos0 + M` are **never loaded** even if poisoned with `NaN`/`±Inf`.

### Theoretical FP16 KV Load Reduction & GRF Pressure Screen for Stage 2

Notice an important boundary effect of preserving exact unmodified `row_block = ceil(row_len / row_splits)` ([xe2_gqa_splitk.hpp:201](../arcane/include/kernels/attention/xe2_gqa_splitk.hpp#L201)):
- On **`31 / 32` (`96.9%`) of positions** (`row_len % row_splits != 0`, e.g., `4097 → 4098` or `32769 → 32770`): adjacent rows `(m0, m1)` share the exact same `row_block`, so splits `0..30` have identical `[k0, k1)` and split `31` differs by 1 key → **`1.999×` (`M = 2, 4`) / `1.500×` (`M = 3`)** fewer KV loads!
- On **`1 / 32` (`3.1%`) of positions** (`row_len % row_splits == 0`, e.g., `4096 → 4097` where `row_block` steps `128 → 129`, or `32768 → 32769` where `row_block` steps `1024 → 1025`): split `sp` shifts by `sp` keys (`sum_{sp=0}^{31} sp = 496` extra non-overlapping union keys), still delivering **`1.78×` (`4K`) / `1.97×` (`32K`)** fewer KV loads for `M = 2, 4` with **0-ULP** invariance!

| Verify Width `M` | Pairing Layout | Steady-State KV Load Savings (`31/32` steps) | Ceiling-Step Savings (`4096→4097` / `32768→32769`) |
|---:|---|---:|---:|
| `M = 1` | 1 unpaired | `1.00×` (exact no-op) | `1.00×` / `1.00×` |
| `M = 2` | 1 pair | **`~2.00×` fewer KV loads** | **`1.78×` / `1.97×`** |
| `M = 3` | 1 pair + 1 unpaired | **`~1.50×` fewer KV loads** | **`1.41×` / `1.49×`** |
| `M = 4` | 2 pairs | **`~2.00×` fewer KV loads** | **`1.88×` / `1.98×`** |

**Stage 2 Register-Pressure Risk Check (`grf_size<128>`, `SG=16`, `NSG=8`):**
- `HD = 128` (`CHUNKS = 1`): `q_reg` + `acc` doubles from `16` to `32` FP32 regs/lane → fits cleanly inside 128 GRFs.
- `HD = 256` (`CHUNKS = 2`, Qwen3.5-4B / Qwen3.8-27B): `q_reg` + `acc` doubles from `32` to `64` FP32 regs/lane (`64` GRFs + `vf16` + scalars ≈ `76–88` GRFs of 128) → **viable, MUST pass IKC `intel-zebin` 0-spill check in Stage 2** (if compiler spills under `grf_size<128>`, test `grf_size<256>` or `NSG=4`).
- `HD = 512` (`CHUNKS = 4`): doubling `q_reg` + `acc` requires `128` FP32 regs/lane alone → **would spill under `grf_size<128>`**; keep `HD = 512` on the independent 1-row path in Stage 2!

## 4. Stage 1 Host 0-ULP Proof Gate

[test_gqa_splitk_shared_kv_652_cpu.cpp](../arcane/tests/test_gqa_splitk_shared_kv_652_cpu.cpp) compiles cleanly against [xe2_gqa_splitk.hpp](../arcane/include/kernels/attention/xe2_gqa_splitk.hpp) with `-DB70_SHARED_HOST_ONLY` and proves:
- Bit-exact `0`-ULP (`memcmp == 0`) parity between independent per-row `GqaSplitKPartKernel` + merge and paired-row union-span shared-FP16-KV load across `M ∈ {1, 2, 3, 4}`, lengths `{127, 128, 129, 4096, 32768}`, split-bucket transitions (`191→192`, `255→256`, `1023→1024`), SWA shifts (`swa_window = 128, 256`), unpaired odd tails, partial acceptance lengths, and poisoned future/expired KV rows (`NaN`, `+Inf`, `-Inf`);
- Verified KV load savings (`~2.0×` for `M = 2, 4` and `~1.5×` for `M = 3` at `4K` and `32K`) plus a negative control confirming that dropping the causal `in0` mask immediately causes detectable divergence.
