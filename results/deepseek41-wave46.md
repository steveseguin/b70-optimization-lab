# DeepSeek-V4.1-Flash-1214 — Wave-46 Receipt

- **Date:** 2026-12-27 (UTC)
- **Models:** `models: opus=W46 kimi=W46 astra=W46 carbon=W46`
- **Playbook:** `playbook: updated(playbook/PATTERNS.md,playbook/ANTI-PATTERNS.md,playbook/hardware/intel-bmg-g31.md)`
- **Binary SHA-256:** `1bec7542530111d0c210160745abff564c15289087825d651faf225e70fc8829` (vs Wave-44 `3824c15c8938a8e6698922f21b6d013fe3ac3e94437b2fa825e5f8aa6cf1f845`)
- **Tokenizer SHA-256:** `79456a42cb6fc953844e4cf98607c79cd95488ae502216a146ef768d31541e24`
- **Scope:** Strictly `mla_moe_tu.o` (`6/8` TUs reused; `muse_tu.o` re-stamped from prior rebase mtime). Hash-pinned `xe2_dsv41_lossless_mla_fast.hpp` untouched (`7305a849...6bd9`).

## Summary
Shipped **Balanced 1-byte split-plane OCP MXFP8/E8M0-32 EP `return` wire** (`B70_DSV41_EP_MXFP8_COMBINE`, default ON for Balanced `M >= 128`, exact `"0"` rollback, `0` extra VRAM reusing `off_hit_[ph]`, `HostCacheKey` bit `25` Balanced-only, banner `ep_mxfp8_comb=0|1`; Lossless `0-ULP` FP32 100% untouched).

> **Note (Lossy Default):** MXFP8 return wire is lossy vs FP16 (`relL2 ~ 0.025`, `cosine >= 0.99964`, `0` NaN/Inf) and enabled by default in Balanced mode (`B70_DSV41_EP_MXFP8_COMBINE=0` restores exact FP16). Live validation passed `3/3` 16K needle, `0.0%` DSpark acceptance delta (`99.057%`), exact rollback SHAs, and identical 64-token output SHAs on all tested `P2048`/`P4096`/`P8192` prompts.

## Probe 46P — Real 6-Card 5-Peer Fan-In (`ZE_AFFINITY_MASK=0,1,2,3,4,5`)
| Kernel (`M=512, D=5120, hits=3072`) | Balanced ms | Zipf (`+27%`) ms | Speedup | Remote PCIe GB/s | Gate |
| --- | ---: | ---: | ---: | ---: | --- |
| FP32 `load_ep_hit<true>` | `1.8284` | `1.8212` | `1.000×` | `28.675` | baseline |
| FP32 `vec4_block` | `1.8285` | `1.8215` | `0.99996×` | `28.674` | **NO-GO (permanently closed)** |
| FP16 `direct_combine_vec8` | `0.9187` | `0.9152` | `1.000×` | `28.535` | baseline |
| **MXFP8 split-plane (`5280 B/row`)** | **`0.5172`** | **`0.5149`** | **`1.776×`** | **`26.135`** | **GO** |

Decode sanity `M=6`: MXFP8 `0.877×` (confirms keeping `M < 128` strictly on FP16 `vec8`). `ZERO_NEW_GPU_FAULTS`.

## Live 6× B70 EP=6 Gate (`TOTAL_NEW_GPU_FAULTS=0`, `journal_k_b_delta=0`)
Model: `DeepSeek-V4.1-Flash-1214` (`UD-IQ2_XXS` + `engram-MXFP8` + `DSpark-Q8_0`, `--kv f16 --spec 5 --slots 1 --ctx 16384`).

### Stage 1 — Balanced Prefill ABBA + Quality Gates (`ok=True`, `new_gpu_faults=0`)
| Prompt | W44 FP16 (`a1/a2` mean) | W46 MXFP8 (`b1/b2` mean) | Delta | Speedup | `bal_rb_mxfp8` (`=0`) |
| --- | ---: | ---: | ---: | ---: | ---: |
| `P2048` | `924.95 ms` (`2,214.2 tok/s`) | **`853.69 ms` (`2,399.0 tok/s`)** | **`-71.26 ms`** | **`+8.35%`** | `926.08 ms` (exact SHA) |
| `P4096` | `1,528.18 ms` (`2,680.3 tok/s`) | **`1,424.36 ms` (`2,875.7 tok/s`)** | **`-103.82 ms`** | **`+7.29%`** | `1,535.14 ms` (exact SHA) |
| `P8192` | `2,714.47 ms` (`3,017.9 tok/s`) | **`2,553.06 ms` (`3,208.7 tok/s`)** | **`-161.41 ms`** | **`+6.32%`** | `2,718.63 ms` (exact SHA) |

- **Mean per-length speedup:** `+7.32%` (`1.0732×`; total `fed_ms`: `5,167.60 → 4,831.10 ms`).
- **Output SHAs:** `9fae1f63581f`, `447a25d6b990`, `6178bd65d940` — identical across FP16, MXFP8, and rollback arms.
- **Banners:** `bal_new_b1=1`, `bal_new_b2=1`, `bal_needle_16k=1`, `bal_rb_mxfp8=0` (`banner_check_ok=true`).
- **16K Needle-in-a-Haystack:** `3/3` (`pass_rate=1.0`, `restored_zero_all=True`).
- **DSpark acceptance parity:** `old=99.057%`, `new=99.057%`, **`rel_delta=0.0%`** (`within_2pct=true`); `code`/`math`/`prose` SHAs identical (`157.4/160.1/155.7 → 158.4/160.6/158.5 tok/s`).

### Stage 2 — Lossless `0-ULP` Golden ABBA (`ok=True`, `new_gpu_faults=0`)
- `P2048`: `4,755.81 → 4,731.49 ms` (`9fae1f63581f` exact)
- `P4096`: `7,680.47 → 7,677.81 ms` (`447a25d6b990` exact)
- `P8192`: `13,895.42 → 13,887.42 ms` (`6178bd65d940` exact)

### Stage 3 — `O mode 0 → R → 1 → R → 0` Roundtrip (`ok=True`, `new_gpu_faults=0`)
- `LL0=5,483.8 ms`, `BAL=1,005.27 ms`, `LL_RT=4,751.37 ms`, `rt_exact=True`.

## Build, `.ze_info`, Audits & Reverted Track B
- **`.ze_info` vs W44:** `images=64`, `kernels=6056 (+16)`, `spills=6 (+0)`, `private_kernels=19 (+0)`, `thread_buffer_kernels=31 (+0)`, `new_or_changed=[]`.
- **Raw ELF MXFP8 kernels:** `EsimdDsv41MxConvertKernel`, `Dsv41MxToFloatKernel`, `Dsv41EpDirectCombineMxKernel<6, 0/1>` — all `grf=128 spill=0 priv=0 ptmb=False slm=0`, `BAD=[]`.
- **Card-4 down-proj epilogue overhead at `M=512` (limit `<= 3%`):** `IQ3_XXS -0.30%/-0.37%`, `IQ2_S +1.00%/+0.73%`, `IQ2_XS -1.97%/-1.64%`, `IQ2_XXS -0.64%/-0.40%` (`M=128` worst `+1.41%`); `24/24` rollback exactness vs HEAD; byte-for-byte OCP CPU reference match (`0` NaN/Inf).
- **Dual Read-Only Audits:** Codex Astra 6.3 (`0 P0, 2 P1, 5 P2`) + Gemini 4 Carbon Pro (`0 P0, 1 P1, 3 P2`) — all P1 + clean P2 fixes folded (`E % 1024 == 0`, overflow-safe `scale_off` & `uintptr_t` checks, `#ifndef B70_XE_LPG` consumer guards in `dsv41_ep.hpp`, strict bit-`25` allowlist across 12 historical CI `hc_key()` suites).
- **CPU & Syntax Gates:** `14/14` DeepSeek CPU suites PASS (`w30c, w30d, w30f, w31–w38, w43, w44, w46`); `syn.sh default rc=0 (91.28s)`, `syn.sh lpg rc=0 (57.12s)`.
- **Track B (`LlMoePfFastV2Kernel`) — Reverted:** Failed IGC `GenXLoadStoreLegalization` on illegal `<256 x i32>` gather (`es::gather<float, 256, 16>`) + exceeded `128` GRFs; cleanly reverted and redesigned by Wave-47 Scout (`d32x8` + `IQ3_XXS CAP=12`, est. `-177 to -330 ms` Lossless `P2048`).
- **Reminder:** `claude` CLI auth token expires between `2027-01-02` and `2027-01-05`.
