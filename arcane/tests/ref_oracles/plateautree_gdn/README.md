# `plateautree_gdn_replay_ref` — Arcane `K8` Pure ISO C99 Zero-Heap Reference Oracle & Simulator

MIT-0 pure **ISO C99**, **zero-heap**, **zero-`libm`** reference oracle and simulator for the four net-new **`K8`** subsystems (`BACKLOG_2027.md:97`):

1. **`PlateauTree` MoE expert-fanout tree pruner** (`ptg_tree_validate`, `ptg_tree_prune`, `ptg_moe_coupon_collector`)
2. **`B<=3..4` Wide-MTP batch gate** (`ptg_wide_mtp_gate_check`, `ptg_wide_mtp_gate_step`)
3. **`CONF_GATE=0.85` confidence hysteresis state machine** (`ptg_conf_init`, `ptg_conf_update`)
4. **`257`-float GDN recurrent state checkpoint / rollback / replay ring** (`ptg_gdn_ring_*`, `ptg_gdn_frame_verify_and_load`, `ptg_gdn_step_apply`)

- **Namespace:** Strictly `ptg_` / `PTG_` (zero symbol or magic-tag collision with `dmtp_gumbel_sampler_ref` [`K_D3_*`, `K_GUMBEL_*`, `PHILOX_*`, `D3Node`, `SamplerReadback516`] or `early_reduction_and_moe_cost_ref` [`ARC_ER_*`, `"ARCE"`]). Frame magic is `"PTG1"` (`0x50544731u`).
- **License:** `SPDX-License-Identifier: MIT-0`
- **Files:** [`plateautree_gdn.h`](../../../include/runtime/plateautree_gdn.h), [`plateautree_gdn.c`](./plateautree_gdn.c), [`test_plateautree_gdn.c`](./test_plateautree_gdn.c), [`README.md`](./README.md)

---

## 1. Verified Sourced Facts (Verbatim — Never Mixed with Simulator Assumptions)

Sources checked read-only on Jan 2, 2027: `BACKLOG_2027.md`, `research/community_models_watch_feb2027.md`, `research/spec_dmtp_d3tree_and_gpu_sampler.md`, and `scratch/early_reduction_and_moe_cost_ref/README.md`.

| Source | Verbatim Verified Threshold / Result | Hardware / Hygiene Context |
| :--- | :--- | :--- |
| **`Gemma 4 26B` `12×4K` Wide MTP** (`BACKLOG_2027.md:33,97`) | `145.39 t/s` (`+91%` at 1 slot; **`0.52×` at `B=12`**) | Fleet silicon (live) |
| **`Dell T2` `R7` Codex-audited** (`BACKLOG_2027.md:33-34,97,213`) | **`B=1 +20–30%` / `B=4 -20–24%`** → **`B<=3..4` gate** (`84/84`, `5/5` SHAs, `0` `WHEA 17` R6B+R7; `Unsloth 26B` `81.45` / `wide4 203.02`, `Bartowski 26B` slot-3 fixed `260/260`) | Win11 native `bmg_g31` |
| **`PlateauTree`** (`arXiv:2612.40521v1`, Dec 24, 2026; `community_models_watch_feb2027.md:76,160`) | Comb-16 `[3,3,2,2]` + **`CONF_GATE=0.85`** (`16 µs` fused Markov builder, `151`-entry LUT) + **on-chip GDN verifier (`63.8×` less HBM vs snapshots; `257`-float record)**. `+15.7%` E2E on `Muse Glimmer 1.5` (`c=1..16`), `+6.0%` on `Qwen3.8-27B` BF16 MTP-5; **`-13.6%` to `-39.5%` regression on `Qwen4-35B-A3B` MoE (`2.3×` expert fanout = `+41.8%` step time)**; `-1.9%` to `-9.4%` on `Qwen3.8-27B + DFlash2-8`. | Author-reported on **Ascend 950DT** (NOT Arcane B70 silicon) |
| **`arXiv:2612.32635`** (Kaleibar et al., Dec 19, 2026; `early_reduction_and_moe_cost_ref/README.md:17`) | Adding one `unique_experts(tree, B)` footprint term lifts MoE cost model **`R²: 0.78 → 0.92`** (`0.90–0.95`), collapsing fitted width cost median **`76%`**, up to **`2×` goodput**. | Author-reported on SGLang |
| **MoE coupon-collector math** (`spec_dmtp_d3tree_and_gpu_sampler.md:417-419`) | `E=256`, `top-k=8`, uniform routing: `M=8` → **`57.4`** unique experts; `M=24` → **`136.5`** (**`2.38×`** expert bytes!). Matches `Level1Techs 2× B70 Qwen4 XeBit8.6`: `MTP-K2` regressed **`-11%` at `C=8`**. | Verified closed-form math + third-party anchor |
| **`Qwen4-35B-A3B` geometry** (`early_reduction_and_moe_cost_ref/README.md:20`) | `qwen4exp`: `40` trunk layers (+1 MTP), `E=256`, `k=8` (+1 shared), `H=2048`, `d_ff=512`. | Local spec |

*Honest gating note:* `PTG_WIDE_MTP_DEFAULT_MAX_BATCH` defaults to **`3`** (conservative) because `Dell T2 R7` already measured **`-20–24%` regression at `B=4`**. `PTG_WIDE_MTP_ALT_MAX_BATCH = 4` (hard ceiling `PTG_WIDE_MTP_MAX_CFG_BATCH = 4`) is provided explicitly for SKUs/models verified positive at `B=4`.

---

## 2. Explicit `[MODEL_ASSUMPTION]` Audit (Synthetic Oracle / Policy Parameters)

Everything below is a synthetic modeling assumption for offline reference verification — **never cite as measured Arcane silicon data**:

| Component | Assumed Parameter(s) | Purpose |
| :--- | :--- | :--- |
| `ptg_tree_cfg_default_qwen4` | `c_base = 1.00`, `c_expert = 0.25`, `c_token = 0.04`, `c_tile = 0.08`, `tile_align = 64` | Synthetic MoE cost surrogate (`C(T) = c_base + c_expert * U(T) + c_token * |T| + c_tile * ceil(|T|/tile_align)`) for pruning regression tests. |
| `ptg_wide_mtp_cfg_default` | `reenable_dwell = 2`, `min_speedup_ratio = 1.02` | Hysteresis recovery dwell and live perf ratio gate (`0`-lag fast-cut on `B > max_wide_batch` or regression). |
| `ptg_conf_cfg_default` | `exit_linear_thresh = 0.78f` (band `0.07f` below `0.85f`), `enter_consecutive = 2`, `exit_consecutive = 3`, `min_dwell_steps = 4`, `recover_consecutive = 3` | Schmitt-trigger hysteresis preventing thrashing around `CONF_GATE=0.85` and fail-closed recovery after NaN/Inf/OOB faults. |
| `ptg_gdn_replay_step_t` / `ptg_gdn_step_apply` | `state[0..255]` = 256-lane recurrent slice; `state[256]` = scalar gate/norm accumulator; deterministic integer bit-mixed delta update (`decay ∈ [0,1]`, `write_beta ∈ [0,2]`) | Placeholder `257`-float recurrence semantics (`arXiv:2612.40521v1` record partitioning not specified in local docs); **serialized `1028 B` payload + `64 B` header ABI (`1092 B` frame) preserves all 257 floats bit-for-bit (`memcmp == 0`)**. |

---

## 3. Build, Test & Zero-Heap `nm -u` Proof

```bash
gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -c plateautree_gdn.c -o plateautree_gdn.o
nm -u plateautree_gdn.o

gcc -std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -ffp-contract=off -fsanitize=address,undefined \
    plateautree_gdn.c test_plateautree_gdn.c -o test_plateautree_gdn
./test_plateautree_gdn
rm -f plateautree_gdn.o test_plateautree_gdn
```

Verified output (`gcc 13.3.0`, Ubuntu 24.04):

```text
--- nm -u plateautree_gdn.o ---
                 U memset
                 U __stack_chk_fail
--- compile & run ASan+UBSan ---
=== Arcane K8 PlateauTree + Wide-MTP + CONF_GATE + GDN Replay Tests ===
  [PASS] test_checksum_kats_and_helpers
  [PASS] test_plateautree_prunes_moe_regression
  [PASS] test_plateautree_modes_and_reuse
  [PASS] test_plateautree_fail_closed_validation
  [PASS] test_plateautree_tile_cliff_guard
  [PASS] test_wide_mtp_batch_gate
  [PASS] test_conf_gate_hysteresis
  [PASS] test_conf_gate_ema_no_poison
  [PASS] test_gdn_bitexact_rollback_and_replay
  [PASS] test_gdn_fail_closed_sentinel_protection
Summary: 10/10 tests passed, 450 assertions, 0 failures
```

Zero `malloc`, `calloc`, `realloc`, `free`, `aligned_alloc`, `posix_memalign`, or `libm` symbols in `plateautree_gdn.o`. All compiled binaries are removed after testing.

---

## 4. `257`-Float GDN Frame ABI (`1092 B`, Little-Endian, Zero Padding)

| Offset | Bytes | Field | Guard |
| :---: | :---: | :--- | :--- |
| `0..3` | 4 | `magic` | `0x50544731u` (`"PTG1"`) |
| `4..7` | 4 | `version` | `1u` |
| `8..15` | 8 | `generation` | Monotonic non-zero ABA guard (`UINT64_MAX` fails closed) |
| `16..19` | 4 | `seq_pos` | Absolute token sequence position |
| `20..23` | 4 | `layer_id` | GDN layer index |
| `24..27` | 4 | `slot_index` | Owning ring slot (catches cross-slot copy/swap) |
| `28..31` | 4 | `payload_floats` | Strictly `257u` |
| `32..35` | 4 | `payload_bytes` | Strictly `1028u` |
| `36..39` | 4 | `flags` | `COMMITTED` (`1<<0`) \| `CHECKPOINT` (`1<<1`) \| `REPLAY_DERIVED` (`1<<2`) |
| `40..43` | 4 | `reserved` | Strictly `0u` |
| `44..47` | 4 | `payload_crc32c` | Castagnoli CRC-32C (`0x82F63B78u`) over bytes `64..1091` |
| `48..55` | 8 | `payload_fnv1a64` | FNV-1a 64-bit over bytes `64..1091` |
| `56..59` | 4 | `total_bytes` | Strictly `1092u` |
| `60..63` | 4 | `hdr_crc32c` | Castagnoli CRC-32C over bytes `0..59` |
| `64..1091` | 1028 | `payload` | `257 × IEEE 754 binary32` LE (`-0.0`, `+0.0`, subnormals preserved; NaN/Inf rejected) |

On **any** validation or replay error, destination `out_state_257` (and optional output ring slot) stays 100% untouched (verified against `0xA5` sentinel fill).

---

## 5. `steve-b70s` `K8` Integration Checklist

- [ ] **Wire `PlateauTree` MoE expert-fanout guard into `D3Tree` scheduler (`TREE_MODE=auto`)**: replace static width defaults on MoE targets (`Qwen4-35B-A3B`, `Agent-Venus`, `Agnes 3.1`) with calibrated `unique_experts` budget cap + `c0 + c_exp*U + c_tok*m + c_tile*ceil(m/64)` cost fits from `early_reduction_and_moe_cost_ref` / `arXiv:2612.32635`, verifying zero sub-`1.0×` regressions across `C=1..16`.
- [ ] **Enforce `B<=3..4` Wide-MTP gate (`PTG_WIDE_MTP_DEFAULT_MAX_BATCH=3` default)**: confirm `Gemma 4 26B` auto-gates off Wide-MTP before `B=4` (`Dell T2 R7` `-20–24%`) and `B=12` (`0.52×`), allowing `max_wide_batch=4` only on SKU/model pairs proven positive at `B=4`.
- [ ] **Attach `CONF_GATE=0.85` Schmitt-trigger hysteresis**: feed draft top-1 confidence into `ptg_conf_sm_t` so high-confidence spans collapse cleanly to full-depth linear chains without flapping at `0.85` and NaN/Inf inputs fail-closed to plain AR.
- [ ] **Replace `[MODEL_ASSUMPTION]` `ptg_gdn_step_apply` body with exact `b70_engine` GDN kernel replay**: preserve the `257`-float record + `64 B` CRC-32C/FNV-1a64/ABA checkpoint ABI inside SLM/register replay (`ndiff = 0` at `T=0` and `T>0` with clamped Coupled Gumbel-Max from `dmtp_gumbel_sampler_ref`), keeping Xe2 GPU shaders at `0` Float64 `.spv` ops and `0/0/0` spills.
- [ ] **Re-run matched AB/BA silicon qualification on `steve-b70s` + `TurinD8`** (`ndiff = 0`, `drafts > 0`, `FAULT_DELTA = 0`, zero sub-`1.0×` MoE regressions) before flipping defaults ON.
