# Wave-29C — DeepSeek-V4.1-Flash-1214 `CommitKvKernel` K-Split DPAS + Entry `NO_COMBINE` HC→INT8 + EP Hardening

- **Date (UTC):** 2026-12-25
- **Binary SHA-256:** `542d4633d7e8e9cde2633bed076dca0088497c935f46d0582edb8f4e76f52178` (`228 MiB`, baseline W29B `3e64d334fe21`)
- **Build:** 1-TU (`mla_moe_tu.o` only, `7/8` reused), `images=62`, `kernels=5346 (+5)`, `spills=6 (+0)`, `priv=21 (+0)`, `tb=33 (+0)`, `new_or_changed=[]`
- **Syntax:** `BMG rc=0 79s`, `XELPG rc=0 57s` (`0` warnings each)
- **Flags:** `B70_DSV41_COMMIT_KV_DPAS_FAST=1` (`HostCacheKey` bit `18`, reclaimed from inert `kWkV2=false` w/ `static_assert`), `B70_DSV41_HC_ENTRY_FAST=1` (`HostCacheKey` bit `19`). Both strictly Balanced/Speed-only (`0` in Lossless).
- **VRAM Delta:** `0 B` extra (`165.98 GiB` single-slot Lossless / `166.21 GiB` single-slot Balanced / `27.544 GiB/card` `1×6 s32`)
- **Parity / Coherence / Faults:** **`4/4` Lossless exact `0-ULP` parity**, **`6/6` Balanced repeat-off and `6/6` repeat-on exact determinism**, `0` WARN across all runs, `C=20` coherence `20/20 OK`, `TOTAL_NEW_GPU_FAULTS=0`.

## Levers & Hardening

1. **`CommitKvKernel` (`B70_DSV41_COMMIT_KV_DPAS_FAST=1`, `HostCacheKey` bit `18`):** Single K-split BF16 DPAS launch computing `comp_kv` + `comp_gate` (ratio-2 `{2,8,14}`) or `comp_kv` alone (ratio-1 `{20}`) reading the FP32 weights once (`M=16..512`, `relL2 2.19–2.22e-6` vs FP64 on BF16-widened model weights; `3.81–3.83e-6` vs shipped `3.84e-6` on full FP32). Card-4 cold-DRAM step (`70 MiB`): `M=16: 362.7 → 145.9 µs (2.49×)`, `M=28: 602.4 → 153.5 (3.92×)`, `M=32: 610.7 → 156.3 (3.91×)`, `M=64: 559.2 → 199.0 (2.81×)`, `M=128: 577.1 → 248.9 (2.32×)`, `M=512: 1,111.0 → 834.3 (1.33×)`.
2. **Entry `NO_COMBINE` HC→INT8 (`B70_DSV41_HC_ENTRY_FAST=1`, `HostCacheKey` bit `19`):** `SliceKernel<false>` + `try_norm_mix` fuses the remaining `7/40` (`10/40` w/ `tap_rows_>0`) blocks (`cur` + `i8_x/s` `0-ULP` `memcmp`; `pre/post/comb` `relL2 1.39e-7`). Card-4 `entry + QKV`: `Q8_0_P` `M=28: 76.1 → 55.5 µs (1.372×)`, `M=32: 76.7 → 57.0 (1.347×)`; `Q6_K` `M=28: 72.7 → 52.5 (1.386×)`, `M=32: 73.6 → 54.5 (1.350×)`.
3. **Astra `xhigh` W28Z–29B inherited fallback P1s + W29C P1/P2 hardening (`dsv41_ep.hpp`, `deepseek41_hc_fast.hpp`, `deepseek41_commit_fast.hpp`, `test_w29a_*`, `test_w29c_*`):**
   - `std::memcpy` replacing all remaining `sycl::float4*` / `sycl::vec<half,4>*` aliasing casts in `dsv41_ep.hpp` (`load_ep_hit<Vec4>`, `EpHcPostCollapse`, direct combines, GPU-route activation copies, FP16 pack).
   - Restored `acc + Value(0.0f)` / `acc + 0.0f` when `HasShexp=false` in both EP6 direct combines (signed-zero `-0.0 + 0.0 = +0.0` exactness).
   - Added EP-N staged `fanout()` `if (!p2p && !local) q(src).wait_and_throw()` and EP-6 staged activation pull `qo.wait_and_throw()`.
   - Removed dead read of uninitialized `y` in `combine_and_project<R, false>` (`deepseek41_hc_fast.hpp:98`).
   - Added device `local_mem_size` / `max_work_group_size` check in `launch_commit_kv`.

## Audits & Card-4 Re-Verification

- **Carbon Pro `32a5355b`:** **`GO`** (`0 P0 / 0 P1 / 4 P2`).
- **Codex Astra 6.3 `high` (`ASTRA_W29C_RC=0`, `338s`):** **`FIX-FIRST`** (`0 P0 / 3 P1 / 5 P2`). All 3 P1s and all 5 P2s folded (plus Carbon Pro P2 #1–#3), including `M=96,129` independent FP64 checks, true subnormal row checks for both `kv` and `gate`, explicit `mode == "sweep"`, and explicit `<exception>`/`<initializer_list>`/`<sycl/sycl.hpp>` headers.
- **Card-4 re-checks (`TOTAL_NEW_GPU_FAULTS=0`):**
  - `test_dsv41_ep_cpu`: `PASS (0 failures)`
  - `test_dsv41_ep_gpu --single-card`: `PASS`
  - `test_w29c_dsv41_hc_entry_fast_gpu`: `OK gate: 227 cases, 0 failed`; `OK qkv: 20 cases, 0 failed`
  - `test_w29c_dsv41_commit_kv_dpas_gpu`: `W29C_SWEEP -Werror` clean; `OK gate: 234 cases, 0 failed`

## Live `6× B70 EP=6` Verification (`slots=1`)

| Metric | W29C=0 | W29C=1 | Notes |
|---|---:|---:|---|
| Lossless parity (`code/math/prose/P2048`) | — | `4/4` exact | `0-ULP` (`commit_kv_dpas_fast=0`, `hc_entry_fast=0` in LL) |
| Balanced repeat determinism (`off_a==off_a2` / `on_b1==on_b2`) | `6/6` exact | `6/6` exact | `off` vs `on`: `P2048/P4096` exact; `code/math/prose/P8192` shifted under bits `18`/`19` |
| `canon_mean` (Balanced ABBA) | `92.16` | `99.75` | `prose` length shifted `out=92 → 192` under bits `18`/`19`; at `out=192`, `code 86.4 → 89.4`, `math 126.1 → 132.8` |
| `P2048` (Balanced ABBA) | `1,762.65` | `1,763.42` | `+0.04%` |
| `P4096` (Balanced ABBA) | `1,910.97` | `1,911.64` | `+0.04%` |
| `P8192` (Balanced ABBA) | `2,205.74` | **`2,208.24`** | `+0.11%` (peak **`2,212.34 tok/s`** on `on_b1`, ATH) |
| `ep_prof_P4096` (`dispatch_enq`) | `1,801.40` (`0.694 s`) | **`1,801.85` (`0.638 s`)** | **`dispatch_enq -56 ms (-8.1%)`** |

## Live `6× B70 EP=6` `1×6 s32` Code-Swarm A/B (`w29c_s32_off` vs `w29c_s32_on`)

| Workload | C | Off Toks / Wall (s) | On Toks / Wall (s) | Off / On Out | Off / On Steady | Off / On PF | Off / On RPM | Off / On ITL p50/p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | `4096 / 29.889` | **`4096 / 29.846`** | `137.0 / `**`137.2`** | `209.3 / `**`209.7`** | `1559.5 / `**`1561.6`** | `32.1 / `**`32.2`** | `46.1/47.8 / `**`46.0/47.6`** |
| `independent` | 32 | `8192 / 49.246` | **`8192 / 49.024`** | `166.3 / `**`167.1 (+0.45% ATH)** | `271.3 / `**`273.4`** | `1558.9 / `**`1563.2`** | `39.0 / `**`39.2 (ATH)** | `48.2/198.5 / `**`47.6/197.8 (ATH)** |
| `shared_prefix` | 16 | `4096 / 15.392` | **`4096 / 15.336`** | `266.1 / `**`267.1 (+0.36% ATH)** | `283.2 / `**`284.4 (ATH)** | `6703.3 / `**`6709.6`** | `62.4 / `**`62.6 (ATH)** | `46.0/47.3 / `**`45.8/47.1 (ATH)** |
| `shared_prefix` | 32 | `7937 / 18.717` | **`8022 / 18.537`** | `424.0 / `**`432.8 (+2.06% ATH)** | `444.5 / `**`453.9 (+2.13% ATH)** | `6768.2 / `**`6787.3 (ATH)** | `102.6 / `**`103.6 (+0.97% ATH)** | `47.6/183.9 / `**`47.1/183.2 (ATH)** |

## `BLOCK_PROFILE=1` (`shared_prefix C=32`, `355` chunks)

| Metric | W29B (`17,026` tok) | W29C (`16,923` tok) | Delta |
|---|---:|---:|---:|
| **`commit_src_s`** | `0.231500 s` | **`0.110635 s`** | **`-120.9 ms (-52.2%, 2.09×!)`** |
| **`hc_norm_s`** | `1.466084 s` | **`1.448348 s`** | **`-17.7 ms (-1.21%)`** |
| `qkv_proj_s` | `1.998231 s` | **`1.989744 s`** | `-8.5 ms` |
| `ep_moe_s` | `10.060087 s` | **`10.019991 s`** | `-40.1 ms` |
| `shexp_s` | `2.040907 s` | **`2.018065 s`** | `-22.8 ms` |
| `mla_attn_s` | `2.200558 s` | `2.205748 s` | `+5.2 ms` |
| `router_top6_s` | `0.476876 s` | `0.482872 s` | `+6.0 ms` |
| `handoff_engram_s` | `0.911869 s` | `0.913294 s` | `+1.4 ms` |
| `wall_s` (`bprof`) | `20.1865 s` | **`19.9963 s`** | **`-190.2 ms (broke <20.00 s!)`** |
| `RPM / ITL p50` | `95.1 / 52.6 ms` | **`96.02 / 51.86 ms`** | **`+0.92 / -0.74 ms`** |
