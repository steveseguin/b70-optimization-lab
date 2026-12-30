# IKC v1.0 Freeze / Owner Sign-Off Packet — Wave-IKC2C

> **LOCAL OWNER SIGN-OFF PACKET ONLY** — **NO `git push --tags`**, **NO `neural.download/ikc` deploy**, **NO public `ikc.pyz` upload**, **NO upstream `llama.cpp` PR** without Steve's explicit sign-off (`AGENTS.md` Authorization Boundary #4). This packet creates **no git tag**, **no commit**, and **no external release**.

- **Date (UTC):** `2026-12-29`
- **Freeze candidate:** `IKC v1.0` (local freeze candidate only — **pending Steve's owner sign-off on ALL 7 remaining gates below**)
- **models:** `opus=none(ikc2b)` `kimi=ikc2c` `astra=none(ikc2b)` `carbon=none(ikc2b)` (`models: {"opus": "none(ikc2b)", "kimi": "ikc2c", "astra": "none(ikc2b)", "carbon": "none(ikc2b)"}`)
- **playbook:** `no-change(local IKC v1.0 freeze and owner sign-off rollup packet; zero kernel or runtime edits)`
- **Frozen IKC Core Baseline:** `2afd494a60` (`git diff 2afd494a60 -- tools/ikc/*.py` is **empty** — zero Core top-level `.py` modifications)
- **Current repo HEAD (pre-Wave-IKC2C):** `7ee753fee6` (`7ee753fee674de8407320947ce43c167b215fc0c`), including Wave-73E `ikc-v0.9-internal` (`bbd24c73a7`), Wave-74 `arcane-v2.9-universal` (`a19f809688`), Wave-IKC2A (`21c1032079`), Wave-IKC2B (`7ee753fee6`).

## 1. Host & Toolchain (`steve-b70s`)

| Item | Verified Value |
| --- | --- |
| Host / GPU | `steve-b70s`, 1× Intel Arc Pro B70 (`0000:43:00.0`, BMG-G31) |
| Compiler | `icpx 2026.3.0 (2026.3.0.20261206)` |
| `ocloc` | `26.44.40734.11` (only version installed; `26.22` absent) |
| Level Zero driver | `1.18.40734+11` |
| Vulkan driver | Mesa `25.2.8-0ubuntu0.24.04.5` ANV |
| System RAM | `117.65 GiB` usable non-ECC DDR4; `offline_blocks=[53, 54, 56, 57]` / `memory55=online` |
| GPU idle state | `CARD0_IDLE=1` |

## 2. Ephemeral `ikc.pyz` Build & Smoke (Wave-IKC2C)

- **Build:** `python3 -B tools/ikc/build_pyz.py --out /tmp/ikc.pyz` → **`39,697 bytes`** (`< 5 MB`), SHA-256 `fce024951a5d8573d30cabed1cc3c8d2a074e6a71dbb5d5f3519e00d3b8a58b9`.
- **`check --demo`:** `python3 -I -S /tmp/ikc.pyz check --demo` → `ok=true, status=pass`, `caught={corrupted_packing, fma_drift, spill, invalid_timing}`, `wall_s=0.07`, `rc=0`.
- **4-profile `scan` (`python3 -I -S /tmp/ikc.pyz scan --profile <p> ...`):**

| Profile | Target | Status | Key Result | rc |
| --- | --- | --- | --- | --- |
| `amd-rocm` | `amd_clean.hsaco` | `pass` | `spill_bytes={value:0, status:pass}` | `0` |
| `nvidia-cuda` | `ptxas_clean.log` | `pass` | `spill_bytes={value:0, status:pass}` | `0` |
| `vulkan` | `results/ikc-vulkan-b70-steve-b70s.json` | `pass` | `spill_bytes={value:null, status:unsupported}` | `0` |
| `intel-xe` | `/tmp/ikc2a_qual/all48.zebin` | `pass` | `variants=82`, `wall_s=0.10` | `0` |

- **Deleted after smoke:** `true` (`/tmp/ikc.pyz` removed immediately after timing; never committed or uploaded).

## 3. Static Lint, Unit Tests & Env Gate (executed clean on `7ee753fee6`)

- `tools/ikc/lint_core.py`: **`0 errors`**

| Test File | Result | Wall Time |
| --- | ---: | ---: |
| `arcane/tests/test_ikc_lints.py` | `12/12 OK` | `1.343s` |
| `arcane/tests/test_ikc_multi_profile_default.py` | `6/6 OK` | `0.006s` |
| `arcane/tests/test_ikc_offline_profiles.py` | `34/34 OK` | `1.102s` |
| `arcane/tests/test_ikc_phase0a_negatives.py` | `120/120 OK` | `0.539s` |
| `arcane/tests/test_ikc_phase2d_tooling.py` | `59/59 OK` | `24.734s` |
| `arcane/tests/test_ikc_vulkan_profile.py` | `17/17 OK` | `2.005s` |
| **Total unit tests** | **`248/248 OK`** | — |

- `arcane/tests/arcane_kernel_gate.py env-check --no-allowlist`: `ok=true`, `scanned=66`, `total_env_headers=0`, `direct_getenv=0`, `direct_any=0`, `transitive_only=0`, `mutable_sites=0`, `violations=[]`, `stale_allowlist=[]`.

## 4. On-Disk Receipt Rollup (verbatim from pinned JSONs)

### 4.1 Phase 3 Qualification — `results/ikc-phase3-qual-steve-b70s.json`

- **`TOTAL_NEW_GPU_FAULTS`:** `0`; **Spills:** `all48.zebin` (`48` distinct kernels) `spills=0, private=0, thread_buffer=0`, `tier_a_runner` `spills=0, private=0, thread_buffer=0` (`ocloc_nonzero_spills=[]` for both).
- **Cross-tier equality (4-process `tier_a_1 → tier_b_1 → tier_b_2 → tier_a_2`):** `4` GGUF tensor hashes matched, `12/12` shared `output_fnv1a64` matched; bit checks: `tier_a_1 152/152`, `tier_b_1 132/132`, `tier_b_2 132/132`, `tier_a_2 152/152`.
- **Measured worst bounds over domains (registered oracle `rel_l2<=5e-4`, `max_abs<=3e-3`, `experimental`):**

| Op | Proj | `max_abs` | `rel_l2` | `max_rel_err_floor` |
| --- | --- | ---: | ---: | ---: |
| `q8_planar_gemm` | `K` | `1.068368e-03` | `2.153647e-04` | `0.05840411797072953` |
| `q8_planar_gemm` | `Q` | `1.800439e-03` | `2.078417e-04` | `0.07141807510378481` |
| `q8_planar_gemm` | `V` | `1.301323e-03` | `2.070875e-04` | `0.04794192819306974` |
| `rms_norm_q8_planar_qkv` | `K` | `1.347619e-03` | `2.154064e-04` | `0.09233457645539923` |
| `rms_norm_q8_planar_qkv` | `Q` | `1.774166e-03` | `2.064961e-04` | `0.09584139103904123` |
| `rms_norm_q8_planar_qkv` | `V` | `1.216983e-03` | `2.143722e-04` | `0.07093458681279122` |
| `unfused_norm256_3_gemm` | `K` | `1.125515e-03` | `2.274003e-04` | `0.06978541996679906` |
| `unfused_norm256_3_gemm` | `Q` | `1.774166e-03` | `2.107687e-04` | `0.08158209854788787` |
| `unfused_norm256_3_gemm` | `V` | `1.216983e-03` | `2.141642e-04` | `0.0718824890685249` |
| `unfused_norm256_grouped_qkv` | `K` | `1.347619e-03` | `2.200965e-04` | `0.09233457645539923` |
| `unfused_norm256_grouped_qkv` | `Q` | `1.774166e-03` | `2.094525e-04` | `0.09584139103904123` |
| `unfused_norm256_grouped_qkv` | `V` | `1.216983e-03` | `2.143722e-04` | `0.0718625467123471` |
| `unfused_norm32_3_gemm` | `K` | `1.125515e-03` | `2.274003e-04` | `0.06978541996679906` |
| `unfused_norm32_3_gemm` | `Q` | `1.774166e-03` | `2.107687e-04` | `0.08158209854788787` |
| `unfused_norm32_3_gemm` | `V` | `1.216983e-03` | `2.141642e-04` | `0.0718824890685249` |
| `unfused_norm32_grouped_qkv` | `K` | `1.347619e-03` | `2.200965e-04` | `0.09233457645539923` |
| `unfused_norm32_grouped_qkv` | `Q` | `1.774166e-03` | `2.094525e-04` | `0.09584139103904123` |
| `unfused_norm32_grouped_qkv` | `V` | `1.216983e-03` | `2.143613e-04` | `0.0718625467123471` |

- **Timing / profiling caveats (verbatim):** `Every call reads the same weights, so part of them can remain in device cache; compare arms, do not read as cold layer cost.` / `SYCL enable_profiling on NEO 40734.11 adds ~16-19 us/launch host timestamp overhead, which inflates multi-launch span when GPU completes faster than host submits. Compare burst_kernel_speedup alongside burst_speedup.`
- **Tier B oracle status:** both `q8_planar_gemm_fp16_dpas_v0` and `rms_norm_q8_planar_qkv_fp16_dpas_v0` are `status=experimental`, `lossless=false`, `task_gate_status=proposed_unpassed`.

### 4.2 Phase 4 `llama.cpp` SYCL Tier A Adapter — `results/ikc-phase4-llamacpp-sycl-adapter-steve-b70s.json`

- **External pinned worktree:** tag `b13808`, commit `3e9bf4a132b462e7400ad94fc9e012d27633d1df`; adapter bundle SHA-256 `172ba2c1c29a8f269cecaa42fee067c4cd18ab580656ef8654e66610b87336e8`; `llamacpp_code_copied_into_arcane=false`, `upstream_pr_opened=false`, `TOTAL_NEW_GPU_FAULTS=0`.
- **Correctness (r2):** `test-backend-ops` Q8_0 **`174/174`** (migrated `m1=21, m2_4=17, m5_8=19`, `cache_packs=56 == cache_invalidations=56`, `cache_bytes_at_exit=0`); 64-token `llama-completion` Arm 0 == Arm 1 SHA-256 **`e31857715d7234a3c46333d64fe0b98c8b88da6819b799d2ab572d78201e7c92`** (`exact_match=true`, Arm 1 migrated `m1=15697, m2_4=244`).
- **`llama-bench` ABBA:** `pp512` geo-mean `1.0018×` (`1.001775`, unmodified `m_too_large`); `tg128` geo-mean **`0.9612×`** (`0.961205`, `exp(log_LCB95)` `0.9590` 2blk / `0.9605` 6rep) → `native_fallback` (M=1 Q8P `0.9719×` + disables native M=1 GLU fusion).
- **Per-bucket verdicts (verbatim from `per_bucket_verdicts`):**

  - `M=1`: native_fallback (0.9719x kernel, 0.9612x E2E tg128 due to GLU unfusion)
  - `M=2..4`: pass (3/3 shapes, 1.0133-1.0327x, LCB95=1.0101-1.0271) — conditional on solving shared-tensor reorder
  - `M=5..8`: pass (2/2 shapes, 1.0514-1.0529x, LCB95=1.0512-1.0524) — conditional on solving shared-tensor reorder
  - `M>8`: native_fallback (out-of-place shadow copy starved native reorder: 18/51 shapes regressed <0.98x, min 0.427x)

### 4.3 Vulkan B70 — `results/ikc-vulkan-b70-steve-b70s.json`

- **`ok`:** `true` on `Intel(R) Graphics (BMG G31)` (`Mesa 25.2.8-0ubuntu0.24.04.5`); `L.ok=true`, `N.ok=true` (all bounded task gates pass).
- **X (spill):** `spill_bytes={value: none, status: unsupported}`, `spill_count={value: 0, status: pass}` — spill_bytes null/unsupported; ANV reports Spill Count only.
- **P-method:** `ok=true` (`P-method (methodology validation only, not rival P)`), `naive/vec` ratio `1.659586×` (`316706.8065` ns vs `190834.8206` ns), `q8_planar_gemm_vec` **`0.176 TFLOPS`**.
- **Rival P:** `unmet_native_fallback` vs `llama.cpp b13808 (3e9bf4a132b4) build-vulkan KHR_coopmat` (`1.83` TFLOPS at `n=8`).

### 4.4 Phase 2 Ledgers — `results/ikc-ledgers-phase2-v2.json`

- **Status:** `merged`; `total_rows=24` (`lossless_rows=12` + `optin_rows=12`).
- **`t_total_dev` measured:** lossless `11/12`, opt-in `11/12`.
- **`S_contracted` non-null:** **`22/24`**.
- **`S_g2_passed` non-null:** **`0/24`** (`0` unverified claims — null is preserved wherever verified G2 receipts from stable manifests are absent).
- **G0 manifests:** `discovered=7`, `stable=1`, `non_stable=6`; direct G3-eligible headers `19` (`18` non-registry).

## 5. Required Honest Remaining Owner Sign-Off Gates (ALL 7)

**`IKC v1.0` is NOT an unconditional public release from this packet.** Steve's explicit sign-off (or closure/waiver) is required for each of the following 7 gates:

1. **ocloc 26.22 N/N+1 ABI comparison pending** — *Status: `pending`. Evidence: `results/ikc-phase3-qual-steve-b70s.json#ocloc_n_minus_1_note`*  
   Only ocloc 26.44.40734.11 is installed on steve-b70s (ocloc_n_minus_1_26_22_present=false); the ocloc 26.22 vs 26.44 N/N+1 ABI comparison remains pending a 26.22 host/binary.
2. **Mesa 25.2.8 ANV spill_bytes=null/unsupported** — *Status: `driver_limitation_honest_null`. Evidence: `results/ikc-vulkan-b70-steve-b70s.json#X`*  
   Mesa 25.2.8-0ubuntu0.24.04.5 ANV does not expose spill-bytes stats: spill_bytes={value:null, status:unsupported} (honest driver limitation); spill_count={value:0, status:pass}.
3. **Vulkan rival P vs frozen llama.cpp b13808 KHR_coopmat unmet** — *Status: `unmet_native_fallback`. Evidence: `results/ikc-phase3-qual-steve-b70s.json#vulkan_rival_p; results/ikc-vulkan-b70-steve-b70s.json#P_method`*  
   P-method PASS at 0.176 TFLOPS (methodology validation only); rival P against frozen llama.cpp b13808 KHR_coopmat (1.83 TFLOPS at n=8) is unmet / native_fallback pending a KHR_coopmat shader or explicit owner waiver.
4. **Phase 2 S_g2_passed numeric closure** — *Status: `pending_numeric_closure`. Evidence: `results/ikc-ledgers-phase2-v2.json#summary`*  
   0 unverified claims recorded (s_g2_passed_non_null_rows=0/24 — never populated with unverified G2 evidence); 22/24 S_contracted measured (s_contracted_non_null_rows=22, lossless_measured_t_total=11, optin_measured_t_total=11). Numeric S_g2_passed closure requires verified G2 receipts from stable manifests on disk.
5. **Tier B kernels remain experimental at v1.0** — *Status: `experimental`. Evidence: `results/ikc-phase3-qual-steve-b70s.json#oracles_updated`*  
   Tier B Q8P + q8_planar_gemm_fp16_dpas_v0 + rms_norm_q8_planar_qkv_fp16_dpas_v0 remain experimental (lossless=false) at v1.0 pending model task gates q8_planar_gemm_real_weight_tasks_v0 and rms_norm_q8_planar_qkv_real_weight_tasks_v0 (both proposed_unpassed).
6. **Phase 4 llama.cpp SYCL Tier A adapter per-bucket verdicts** — *Status: `mixed_per_bucket_native_fallback`. Evidence: `results/ikc-phase4-llamacpp-sycl-adapter-steve-b70s.json#per_bucket_verdicts`*  
   M=2..4 pass 1.013–1.033× (exact 1.0133–1.0327×, 3/3 shapes); M=5..8 pass 1.051–1.053× (exact 1.0514–1.0529×, 2/2 shapes); M=1 native_fallback 0.972× kernel (0.9719×) / 0.961× E2E tg128 (0.9612×) due to GLU unfusion; M>8 native_fallback due to 18/51 shared-tensor reorder regressions <0.98× down to 0.427× (10.97→25.84 µs on k=2048,n=32). v2 needs direct native-reorder layout consumption.
7. **Authorization Boundary #4 publication gates** — *Status: `owner_approval_required_not_authorized`. Evidence: `AGENTS.md Authorization Boundary #4`*  
   NO git push --tags, NO neural.download/ikc deploy, NO public ikc.pyz upload, and NO upstream llama.cpp PR without Steve's explicit sign-off.

## 6. Authorization Boundary #4 — Publication Gates

- **Scope of this deliverable:** LOCAL OWNER SIGN-OFF PACKET ONLY (2 files under `results/`). Zero kernel, runtime, `tools/ikc/*`, `CURRENT.md`, or `playbook/*` edits.
- **NOT authorized / NOT performed:** `git push --tags` (no tag created at all), `neural.download/ikc` deploy, public `ikc.pyz` upload, upstream `llama.cpp` PR. Each requires **Steve's explicit sign-off**.

## 7. Pinned `results/ikc-*.json` Receipts (21 pre-existing evidence receipts)

Every byte size and SHA-256 below was computed directly from on-disk file contents with Python (`hashlib.sha256` + `len`). The count excludes this packet's own JSON file.

| Receipt | Bytes | SHA-256 |
| --- | ---: | --- |
| `results/ikc-direct-consumers-phase2-v0.json` | 56,589 | `d6ddafe0bc1ed5712f60e1c0f7d2334632d9af86309f4105e5faaee20dfacb52` |
| `results/ikc-ledgers-phase2-v1.json` | 40,765 | `432a9667ba31ec204e2c3581ab7d0bfff1ca7ee0665ae9a0e0835def0b5f3d9a` |
| `results/ikc-ledgers-phase2-v2.json` | 62,191 | `3a21306788d566b7621114e12e9cdb5e4d1e5ee390586e977032c4cc64b89034` |
| `results/ikc-nemochonk-qual-steve-b70s.json` | 11,737 | `9dbc8d589a11b5325d40887a0537a9604d4354b39dd7c68f54aba5aec8230d0b` |
| `results/ikc-neo40734-launch-steve-b70s.json` | 105,397 | `f13f37ddddea913374e7445252fbc9cced9bd404bc918516bf6f9d8ad59dfaec` |
| `results/ikc-phase0a-wave68.json` | 2,541 | `656ba98635756d36854eeb683d1c0f2da4121f221876e776fdc632528bd65df3` |
| `results/ikc-phase0b-wave69.json` | 1,767 | `ea25114014501bc42f37899040f2ae1b62f171f0c97984a73e04d8e25761c54a` |
| `results/ikc-phase0c-wave71.json` | 187,909 | `326c325fac0bce446af69a71934ca5a0d22ff07ca186fd45a20121e86f865218` |
| `results/ikc-phase1-wave72.json` | 10,759 | `cb449b4a24f42d8d15bc5c10fdc3558884964e7a74a2db3573514b8c6c7b666a` |
| `results/ikc-phase2a-wave73a.json` | 24,277 | `e9f013dedeaa869f2adac279c62ab54d3dca9ccc74f1d93ae75864c672d8fe93` |
| `results/ikc-phase2b-wave73b.json` | 16,269 | `3b77785fdd0ef6432bab070b9fbb0733caec4c1d8de766d6d0670ccb77c76377` |
| `results/ikc-phase2c-wave73c.json` | 13,765 | `e75936fcd7aaadf2ab553e21701f1c8a998cf661c63035b3b6e2c4532d47010b` |
| `results/ikc-phase2d1-wave73d1.json` | 6,231 | `dfda31e8337d70be77d71795b3e78bc51a30add343f7a1e28735580223ce214f` |
| `results/ikc-phase2d2-wave73d2-live.json` | 319,984 | `dee376f849da93c81baf0bff424e28230c3e18e72cf36aca2d665a183d1df473` |
| `results/ikc-phase2d2-wave73d2.json` | 4,605 | `e6bdbd963515fd9c3509af7def2d4900b0d7ad27ba02ec8522905a35a8ba713a` |
| `results/ikc-phase3-qual-steve-b70s.json` | 37,369 | `93ae3cc1c1bd765615298e1c29519fdd742b7d47df2bddf3a8806ab5dd7c667a` |
| `results/ikc-phase4-llamacpp-baseline-steve-b70s.json` | 4,468 | `2f40c7298072f2918ceb91209c3f481f83977a3da1aa12206d4bce4d895f54b8` |
| `results/ikc-phase4-llamacpp-sycl-adapter-steve-b70s.json` | 10,354 | `6d441e52b3df3c8f57107c98ae3f6014b8c2c2a933e227008d4b675e853b36a0` |
| `results/ikc-tierb-q8p-staging-steve-b70s.json` | 4,046 | `db3a4632e56661d296e163c05bdc7de01b32d49e48bbb61ee70ab21bfa043aac` |
| `results/ikc-v0.9-internal-wave73e.json` | 3,788 | `8a16e5f1937f6dfa0d21c81a8937ec375d00dd7a140d0fbda79189c28b466089` |
| `results/ikc-vulkan-b70-steve-b70s.json` | 13,098 | `c0e6376fa3b70833371e10f22248a9107647041867bf2a9dca7f9a407b8f051f` |
