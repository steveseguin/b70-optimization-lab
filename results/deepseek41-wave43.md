# DeepSeek-V4.1-Flash Wave-43 Receipt (`mla_moe_tu.o`)

- **Date (UTC):** `2026-12-27`
- **models:** `opus=W43 kimi=W43 astra=W43 carbon=W43`
- **playbook:** `updated(playbook/PATTERNS.md, playbook/ANTI-PATTERNS.md)`
- **Binary SHA-256:** `31a343bb4e0199095f363a14e77dc345f08d9bad4f137cf21c9bd66e82d6159f` (baseline Wave-42 `91c5012ffedc9d816ea4d104707de3c27095732893fbb5f6b31718917c2cb65d`)
- **Build & `.ze_info`:** `BUILD2_EXIT=0` (`7/8` TUs reused, compiled only `mla_moe_tu.o`; `qwen4_tu.o` and `muse_tu.o` re-stamped on build 1 after rebase mtimes). `images=64`, `kernels=6028 (+13)`, `spills=6`, `private_kernels=19`, `thread_buffer_kernels=31`, `new_or_changed=[]`. All 4 `LlPfFastQ6Kernel<0,1,3,4>` are `grf=128 spill=0 priv=0 ptmb=False slm=0`; both `DownWideKernel<IQ2_XS, half|float>` are `grf=128 spill=0 priv=0 ptmb=False slm=4096`.
- **Faults:** `TOTAL_NEW_GPU_FAULTS=0`, `journal_k_b_delta=0` across all live 6x B70 EP=6 runs (`O mode` check `faults=0`). One early standalone Track A Card-4 `exp` harness fault is honestly recorded at `tmp_w43a_fault1` (`0000:a3:00.0`, `00:49:39`; `0` faults on final Track A `fin`/`h` gates and `0` faults on Track B).

## Summary of Changes

1. **Track A1 — Register-transposed `Q6_K` `ll_pf_fast` (`0-ULP` Lossless prefill, `B70_DSV41_LL_PF_FAST_Q6K`, exact-`"0"` rollback):** `1.38x–2.03x` standalone Card-4 cold-DRAM at `M=512`, `GATE_TOTAL cells=960 failed=0 values=2,175,614,976 diff_bits=0`.
2. **Track A2 — `DSpark` `warm_tp_head()` (`B70_DSV41_DSPARK_WARMUP`, exact-`"0"` rollback):** Zero-fills `L_.head_in` / `rb.tp.head_in` and warms the packed 6-card head once (`122.341 -> 0.291 ms` standalone first draft; live `cold_probe first_step` **`60.67 ms` (W42) / `57.62 ms` (`WARMUP=0`) -> `40.28 ms` (`WARMUP=1`)**).
3. **Track B1 — `dsv41_ep.hpp` `profile_ep_` combine timing fix:** Waits directly on local `cev` when `profile_ep_ && async_combine_` (zero overhead when `profile_ep_ == false`, avoids retaining stale completed events). Dropped neutral `B70_DSV41_EP_COMB_FAST` (`1.0045x/1.0047x`).
4. **Track B2 — `IQ2_XS` `M=301..512` (`DownWideKernel<GGML_IQ2_XS, T>`, `B70_DSV41_IQ2XS_M512`, exact-`"0"` rollback, Balanced/Speed only):** `1.036x–1.115x` standalone Card-5 `token_rows` across 43/64 experts (`IQ2_GATE checks=33 failures=0`); cached per graph as `moe_iq2xs_m512_` to preserve `HostCacheKey` arithmetic identity.
5. **Track C — Strict CPU/CI gate & hygiene:** `arcane/tests/test_dsv41_w43_cpu.py` (`10/10 PASS` with `--require-track-a`, registered in `.github/workflows/repository-hygiene.yml`).

## Live 6x B70 EP=6 Results (`UD-IQ2_XXS` + `engram-MXFP8` + `DSpark-Q8_0`, `--kv f16 --spec 5 --slots 1`)

### Lossless `0-ULP` Prefill ABBA & Rollbacks (from partial Stage-1 log)

| Prompt | W42 old mean (ms) | W43 new mean (ms) | W43 vs W42 | `Q6K=0` (ms) | `LL_PF_FAST=0` (ms) | Stacked `ll_pf_fast` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| P2048 | 5219.935 | 4962.355 | **`+5.19%`** (392.342 -> 412.707 tok/s) | 5180.92 | 5704.73 | `+14.96%` |
| P4096 | 8271.635 | 7999.235 | **`+3.41%`** (495.186 -> 512.049 tok/s) | 8240.36 | 9103.73 | `+13.81%` |
| P8192 | 14831.275 | 14465.685 | **`+2.53%`** (552.346 -> 566.306 tok/s) | 14858.23 | 16349.0 | `+13.02%` |

- **Lossless `0-ULP` token-ID parity:** `P2048`, `P4096`, `P8192` **100% exact** (`sha`: `9fae1f63581f`, `447a25d6b990`, `6178bd65d940`).
- **`O mode 0 -> R -> 1 -> R -> 0` roundtrip:** `@@OK` / `@@OK`, `[DeepSeek41] DSpark head warmup done in 291.9 ms`, Lossless `P2048` **`exact=True`** (`9fae1f63581f`), `faults=0`.

### Balanced Prefill ABBA, Cold Warmup & Track B2 Rollback

| Prompt | W42 warmed ref (ms) | W43 new mean (ms) | W43 vs W42 | `IQ2XS_M512=0` (ms) | W43 gen (tok/s) |
| --- | ---: | ---: | ---: | ---: | ---: |
| P2048* | 1107.06 | 1051.665 | **`+5.27%`** (1849.945 -> 1947.388 tok/s) | 1547.6 | 160.56 |
| P4096 | 1541.99 | 1531.83 | **`+0.66%`** (2656.308 -> 2673.926 tok/s) | 1541.88 | 159.279 |
| P8192 | 2758.3 | 2724.065 | **`+1.26%`** (2969.945 -> 3007.27 tok/s) | 2744.25 | 157.819 |

- `*` `bal_old_a2` and `bal_rb_iq2xs_off` skipped `cold_probe`, so their `P2048` (`1518.66` / `1547.6 ms`) absorbed cold JIT warmup; `P2048` compares against warmed `bal_old_a1`, and `P4096`/`P8192` are full 4-arm warmed ABBA. `bal_rb_iq2xs_off` reverted `P4096` to `1541.88 ms` (vs W42 `1541.99 ms`) and `P8192` to `2744.25 ms` (vs W42 `2758.30 ms`).
- **Cold warmup probe (`B70_DSV41_DSPARK_WARMUP=1` vs `=0` vs W42):** `first_decode_step_ms` **`60.67 ms` (W42) / `57.62 ms` (`WARMUP=0`) -> `40.28 ms` (`WARMUP=1`, `-33.6%` vs W42)**; `cold_probe gen_ms` **`134.83 / 130.71 -> 114.87 ms`**; steady `32.07–32.19 ms` across all arms.

## Dual Read-Only Audits & Fixes

- **Codex Astra 6.3 (`high`):** `0 P0, 3 P1, 6 P2`. **Gemini 4 Carbon Pro:** `0 P0, 1 P1, clean P2s`.
- All P1 and clean P2 fixes folded before build: zero-filled warmup `head_in` buffers (`q.memset`), `#ifndef B70_XE_LPG` on `tp_head_warm_`, LPG/NO_FMA short-circuit in `q6k_env_enabled()`, cached `moe_iq2xs_m512_` per graph + `static const bool`, updated `tok_rows_512_effective()` for `IQ2_XS` `M>300`, tightened `ll_pf_fast_effective()` `q6` `min_m(q6k_dual_qkv)`, direct `cev.wait_and_throw()` under `profile_ep_` without retaining completed event, and fixed `test_dsv41_w43_cpu.py` (`16`-lane FP32 reduction tree `8->4->2->1` + cancellation regression + bitwise compare, `random.Random(7)` loop, real `pf_q6k_pollutes_master` mutation).
