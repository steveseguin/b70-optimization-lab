# Wave-2AO — Muse Glimmer 1.5 `256K–1M` Long-Context + Optional FP4 Global KV (`39× f16 + 13× fp4`)

- **Date (UTC):** `2026-12-28T00:17:09.118638+00:00`
- **Host / Device:** `steve-b70s` (`1× Intel Arc Pro B70`, BMG-G31, `0000:43:00.0`, 32 GiB GDDR6)
- **models:** `opus=claude-opus-5-6(2ao-impl) kimi=k3.2-flash(2ao-tests,2ao-bench) astra=gpt-6.3-astra(high-audit) carbon=pro(2ao-scout,2ao-audit,4c-scout)`
- **playbook:** `updated(playbook/PATTERNS.md,playbook/ANTI-PATTERNS.md)`
- **Binary SHA-256:** `076807e7867cd9bc00d60e8b1cd1a77426a7809f8447574473039f993581286b` (baseline `538685a65949246b3da44c89e4a4da6437dd9b3cedc28de927c8bdcdef244b7a`)
- **`.ze_info`:** `images=64 kernels=6184 (+17) spills=19 priv=17 tb=42 new_or_changed=[]`
- **`TOTAL_NEW_GPU_FAULTS`:** `0`

## Scope & Isolation
- Strictly disjoint from `deepseek41_*.hpp`, `mla_moe_tu.o`, `arcane/include/**`, `b70_engine.cpp`, and the 7-field `MuseLayerKvDesc` ABI.
- Files: `muse_glimmer_gqa16_decode.hpp`, `muse_glimmer_fp4_kv.hpp` (new), `muse_glimmer_graph.hpp`, `test_muse_2ao_m1_attn_gpu.cpp`, `test_muse_2ao_fp4_kv_gpu.cpp`, `test_muse_2ao_fp4_wiring_cpu.cpp`, `bench_muse_2ao_longctx.py`.
- `--kv f16` remains default everywhere; `--mode lossless` remains `100% 0-ULP` (FP4 fails closed on `--mode lossless`, `--kv f16`, and `tp!=1`). Every FP4 result below is explicitly labeled **`compressed-kv:39xf16+13xfp4`** (Balanced/Speed only).

## Standalone Verification & Dual Audits
- `test_muse_2ao_m1_attn_gpu`: **`PASS checks=188 failures=0 skipped=0`**, `images=6 kernels=719 spills=0 priv=0 tb=0`, `NEW_FAULTS=0`.
  - Cold-DRAM 3-round ABBA: `131K` `Roles 461.84 µs` → **`M1S8_128 259.65 µs (274.6 GB/s, 1.779×)`** (`splits=256: 403.71 µs`); `262K` `Roles 916.34 µs` → **`M1S8_128 465.67 µs (306.2 GB/s, 1.968×)`** (`splits=256: 676.70 µs`).
- `test_muse_2ao_fp4_kv_gpu` (re-verified post-audit with `QkPrepFp4Kernel` + `MuseGqa16Fp4VerifyKernel` live smokes): **`PASS checks=4334 failures=0 skipped=0`**, `FP4_OR_M1_SPILL_HITS: []`, `NEW_FAULTS=0`.
  - Outlier round-trip: `FP4-G32-F16` `relL2=3.80%` vs `E8M0` `11.83%` (**`3.11×` better**, ratio `0.3211`).
  - GPU round-trip & compact byte diffs: `0` on both `F16` and `E8M0`.
  - Prod smokes: `F16` `qkprep_v_relL2=0.1215 verify_launched=1 finite=1`; `E8M0` `qkprep_v_relL2=0.1691 verify_launched=1 finite=1`.
- `test_muse_2ao_fp4_wiring_cpu`: **`checks=1060 failures=0 -> PASS`** (normal + ASan/UBSan).
- Dual audits: Carbon Pro `2c5a46c8` (`PASS_WITH_FIXES`, `0/1/7`); Codex Astra 6.3 `high` (`0` prod P0/P1, test `1/4/5`) — all P0/P1 and clean P2 fixes folded.
- Negative fail-closed checks: `lossless_f16` and `balanced_f16` both rejected cleanly (`NEW_FAULTS=0`).

## Lossless `--kv f16` Golden Invariance (`B70_MUSE_GQA16_M1_FAST` `1` vs `0`)
- `UD-Q5_K_XL`: `1` & `0` both `pass=True df2_parity=True shas_match_expected=True default_vs_rollback_shas_equal=True` (`dfddca5525e4`, `6b8fa94bc693`, `2876ef1b54c0`, `72bbf20b2ce6`, `e3e04cea2f5e`, `df2=41873888adcf`).
- `UD-Q4_K_XL`: `1` & `0` both `pass=True df2_parity=True shas_match_expected=True default_vs_rollback_shas_equal=True` (`6c48b26035f1`, `99a6573e921d`, `8696824e2324`, `0f095ae84a0d`, `e3e04cea2f5e`, `df2=580691e9c241`).

## Live Fresh-Server ABBA: `B70_MUSE_GQA16_M1_FAST` (`0→1→1→0`, `--kv q8_0` Hybrid, `NEW_FAULTS=0`)
| Model | Ctx | Prefill `0→1` tok/s | P ratio | Decode `0→1` tok/s | Speedup | `ms/tok 0→1` | `sha12_equal` | NIAH |
|---|---:|---|---:|---|---:|---|---|---|
| `UD-Q4_K_XL` | 131072 | 1218.61 → 1217.46 | 0.9991 | **29.17 → 31.81** | **1.0906×** | 34.286 → 31.438 | `True` (`unchanged`) | `4/4` |
| `UD-Q5_K_XL` | 131072 | 1305.02 → 1305.06 | 1.0000 | **21.63 → 22.98** | **1.0623×** | 46.232 → 43.522 | `True` (`unchanged`) | `4/4` |
| `UD-Q4_K_XL` | 262144 | 914.77 → 914.50 | 0.9997 | **24.50 → 29.77** | **1.2152×** | 40.812 → 33.586 | `True` (`unchanged`) | `4/4` |

## Compressed FP4 Global KV (`compressed-kv:39xf16+13xfp4`, `fp4_global_fmt=f16`, Balanced, `NEW_FAULTS=0`)
### Quality & Multi-Slot Unlock (`fp4_quality`)
- **Toolcall (`UD-Q4_K_XL`, `8K`):** `json_valid=6/6`, `schema_pass=6/6`, `pass=True`.
- **8K Balanced DFlash-2 acceptance vs `hyb_q8`:** `0.2979 → 0.3064` (**`+2.85%`**), `tok/step` `5.3466 → 5.5013`, decode `152.83 → 156.94 tok/s` (`pass=True`).
- **`UD-Q5_K_XL` `--slots 8 --ctx 262144` unlock:** **`195.51 tok/s` agg**, **`28.83 GiB` VRAM**, `oom=False`, `faults=0`, `pass=True` (previously `-3.98 GiB OOM` on `hyb_q8`).

### Long-Context NIAH & `1M` Smoke (`UD-Q4_K_XL`, `HOST_EMBED=1`)
| Scope | Ctx | Depth | Prefill tok/s | Decode tok/s | `ms/tok` | VRAM GiB | NIAH | Faults |
|---|---:|---:|---:|---:|---:|---:|---|---:|
| `fp4_niah` | 262144 | 10% | 675.8 | **29.95** | 33.384 | 14.48 | `True` | 0 |
| `fp4_niah` | 262144 | 50% | 675.6 | **30.11** | 33.214 | 14.48 | `True` | 0 |
| `fp4_niah` | 262144 | 90% | 675.7 | **30.13** | 33.185 | 14.48 | `True` | 0 |
| `512K targeted 50% (1/1)` | 524288 | 50% | 412.6 | **26.38** | 37.913 | 15.39 | `True` | 0 |
| `1M load+smoke (64p/16d)` | 1048576 | — | 526.2 | **36.30** | — | **17.22** | smoke | 0 |

- Honest prefill tradeoff: `UD-Q4_K_XL` `262K` FP4 prefill `675.7 tok/s` vs `hyb_q8` `914.5 tok/s` due to per-tile FP4 nibble unpack; decode is slightly faster (`30.11` vs `29.77` with `M1S8_128`, `24.50` with legacy `Roles`) at half the global KV VRAM.
- Clean-room optimization backlog (7 profile-gated leads): [notes/2026-12-27-muse-cleanroom-backlog.md](../notes/2026-12-27-muse-cleanroom-backlog.md).
