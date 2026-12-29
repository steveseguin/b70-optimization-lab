# Wave-IKC2A — Phase 3 Real-Weight Qualification (`steve-b70s`, `0000:43:00.0`)

- **models:** `opus=task-26120 kimi=task-26121 carbon=61f4664e astra=task-26148`
- **playbook:** `updated(playbook/ANTI-PATTERNS.md)`
- **Core baseline:** `2afd494a60` (`git diff 2afd494a60 -- tools/ikc/*.py` empty)
- **Host / Card:** `steve-b70s`, `0000:43:00.0` (Intel Arc Pro B70, BMG-G31, driver `1.18.40734+11`), `icpx 2026.3.0 (2026.3.0.20261206)`, `ocloc 26.44.40734.11` (`ocloc 26.22` not installed on this host — N/N+1 ABI check pending).
- **GGUF (read-only):** `Qwen3.5-9B-Q8_0.gguf` (`9,527,502,048 B`, pinned SHA-256 `809626574d0cb43d4becfa56169980da2bb448f2299270f7be443cb89d0a6ae4`), layer `blk.3.{attn_q,attn_k,attn_v,attn_norm}`.
- **Faults / Spills:** `TOTAL_NEW_GPU_FAULTS=0`; `all48.zebin` (`48` distinct kernels) `spills=0, priv=0, tb=0, ocloc_nonzero_spills=[]`; `tier_a_q8p_qual_runner` `spills=0, priv=0, tb=0, ocloc_nonzero_spills=[]`.

## 1. Cross-Tier Correctness & Bit Equality (4-Process Spec §4.4 Campaign)

Campaign order: `tier_a_1 → tier_b_1 → tier_b_2 → tier_a_2` (2 fresh processes per arm, `B70_PROF=0`, `-Werror` clean on all targets; `-Wno-deprecated-declarations` on Tier A SYCL only for pre-existing `it.barrier`).

- **Cross-tier automated Python gate:** `PASS` across all 4 runs, 4 GGUF tensor `fnv1a64` hashes identical, **`12/12` shared `output_fnv1a64` bit-exact** (`q8_planar_gemm` + `rms_norm_q8_planar_qkv`, Q/K/V, `prng_std1` + `prng_outlier_pm16`).
- **Bit invariance (`M=1..8` vs `M=1` rows + shortlist `N=512` vs full head `M=1..8`):** `tier_a_1 152/152`, `tier_b_1 132/132`, `tier_b_2 132/132`, `tier_a_2 152/152` passed.

### Measured FP64 Worst Bounds (identical across all 4 runs)

| Operation | Proj | `max_abs` | `rel_l2` | `max_rel_err_floor` | Registered Oracle Bound |
|---|---|---:|---:|---:|---|
| `q8_planar_gemm` | Q | `1.800439e-3` | `2.07842e-4` | `0.071418` | `rel_l2<=5e-4`, `max_abs<=3e-3` (`experimental`) |
| `q8_planar_gemm` | K | `1.068368e-3` | `2.15365e-4` | `0.058404` | `rel_l2<=5e-4`, `max_abs<=3e-3` (`experimental`) |
| `q8_planar_gemm` | V | `1.301323e-3` | `2.07087e-4` | `0.047942` | `rel_l2<=5e-4`, `max_abs<=3e-3` (`experimental`) |
| `rms_norm_q8_planar_qkv` | Q | `1.774166e-3` | `2.06496e-4` | `0.095841` | `rel_l2<=5e-4`, `max_abs<=3e-3` (`experimental`) |
| `rms_norm_q8_planar_qkv` | K | `1.347619e-3` | `2.15406e-4` | `0.092335` | `rel_l2<=5e-4`, `max_abs<=3e-3` (`experimental`) |
| `rms_norm_q8_planar_qkv` | V | `1.216983e-3` | `2.14372e-4` | `0.070935` | `rel_l2<=5e-4`, `max_abs<=3e-3` (`experimental`) |

Both oracles stay `status: "experimental"`, `lossless: false`, `called_lossless: false` pending model task gates (`q8_planar_gemm_real_weight_tasks_v0` and `rms_norm_q8_planar_qkv_real_weight_tasks_v0`, proposed/unpassed).

## 2. Tier B (`imm` / `reg`) vs Tier A Parity (`q8_planar_gemm` Q, 2-Process Mean of Medians, µs/call)

*Cache-assisted caveat:* every call reads the same weights, so part of them can remain in device cache; compare arms, do not read as cold layer cost.

| `M` | Tier A `single` / `burst_span` / `burst_k` | Tier B `imm` `single` / `burst_span` / `burst_k` | Tier B `reg` `single` / `burst_span` / `burst_k` |
|---:|---:|---:|---:|
| 1 | `53.23` / `54.14` / `53.79` | `54.01` / `54.62` / `54.19` | `53.91` / `54.71` / `54.25` |
| 4 | `54.66` / `55.47` / `55.12` | `54.79` / `55.62` / `55.18` | `54.84` / `55.66` / `55.21` |
| 5 | `54.53` / `55.41` / `55.03` | `55.13` / `56.02` / `55.58` | `55.13` / `55.84` / `55.38` |
| 8 | `55.16` / `56.04` / `55.67` | `56.15` / `57.09` / `56.65` | `56.15` / `56.81` / `56.35` |

## 3. Fused `rms_norm_q8_planar_qkv` vs Fastest Unfused (§3.2 Separate Verdicts)

**Profiling caveat (critical finding):** On `steve-b70s` NEO `40734.11`, SYCL `enable_profiling` injects ~`16–19 µs/launch` host timestamp overhead (`norm256`: `1.8 µs` kernel vs `20.6 µs` `burst_span`), inflating multi-launch `span` when the GPU finishes faster than the host submits. Both `span` and `kernel_sum` ratios are reported below:

| `M` | Fastest Unfused Baseline | Launches | `single_span` | `single_k` | `burst_span` | `burst_k` | §3.2 Verdict |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | `norm256+3_gemm` | `4 → 1` | `1.234–1.238×` | `0.991×` | `1.088–1.093×` | **`0.978×`** | Span gain is a profiling-gap mirage; pure kernel time slightly slower at `M=1` |
| 4 | `norm256+3_gemm` | `4 → 1` | `1.275–1.276×` | `1.027–1.028×` | `1.116–1.118×` | **`1.017–1.018×`** | **Fused wins (modest `+1.7–1.8%` kernel time)** |
| 5 | `norm256+grouped_qkv` | `2 → 1` | `1.122–1.125×` | `0.897–0.900×` | `0.892–0.894×` | **`0.890–0.892×`** | **Unfused wins — CLOSED for `M=5..8`** |
| 8 | `norm256+grouped_qkv` | `2 → 1` | `1.162–1.166×` | `0.934–0.935×` | `0.934–0.936×` | **`0.932–0.933×`** | **Unfused wins — CLOSED for `M=5..8`** |

## 4. Vulkan Rival `P` & Audit Resolution

- **Vulkan `P-method`:** `PASS` ([`results/ikc-vulkan-b70-steve-b70s.json`](ikc-vulkan-b70-steve-b70s.json), non-coopmat `q8_planar_gemm_vec` `0.176 TFLOPS`).
- **Vulkan rival `P`:** **Unmet / `native_fallback`** against frozen `llama.cpp b13808` Vulkan (`KHR_coopmat`, `1.83 TFLOPS` at `m=4096, n=8, k=14336`; [`results/ikc-phase4-llamacpp-baseline-steve-b70s.json`](ikc-phase4-llamacpp-baseline-steve-b70s.json)). Requires a coopmat shader or explicit owner waiver.
- **Audits resolved:** Carbon Pro R1 (`61f4664e`, `FAIL P0=0/P1=1/P2=6`) and Codex Astra 6.3 `high` R1 (`task-26148`, `FAIL P0=0/P1=6/P2=2`) — all P1s + clean P2s fixed in one pass and re-verified live on the 4-process campaign.
- Raw JSON receipt: [`results/ikc-phase3-qual-steve-b70s.json`](ikc-phase3-qual-steve-b70s.json).
