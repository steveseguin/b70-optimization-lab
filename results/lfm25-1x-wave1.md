# Wave-LFM1 — `LFM2.5-24B-A2B-Q8_0` (`lfm3_tu.o`) `Q8_0_P` MoE + `B70_PROF` + `ocloc 26.44` `256-GRF` Probe

- **Host / Device:** `steve-b70s` (`1× Intel Arc Pro B70`, BMG-G31, `0000:43:00.0`, 32 GiB GDDR6)
- **models:** `opus=claude-opus-5-6(lfm1-impl,lfm1-fixes) kimi=k3.2-flash(lfm1-tests,lfm1-bench)+k3.1-pro(256grf-probe) astra=gpt-6.3-astra(high-audit,high-reaudit) carbon=pro(cross-lane-scout,lfm1-audit)`
- **playbook:** `updated(playbook/hardware/intel-bmg-g31.md,playbook/PATTERNS.md)`
- **Binary SHA-256:** `0758ba3d85a8be240c21eb7eed30223799136d67cac3017efba7bb10a8d40777` (baseline `076807e7867cd9bc00d60e8b1cd1a77426a7809f8447574473039f993581286b`)
- **`.ze_info`:** `images=64 kernels=6203 (+19) spills=19 priv=17 tb=42 new_or_changed=[]`
- **`TOTAL_NEW_GPU_FAULTS`:** `0`

## Scope, Isolation & Defaults
- Strictly disjoint from `deepseek41_*.hpp`, `mla_moe_tu.o`, `arcane/include/**`, and `muse_glimmer_*.hpp`.
- Files: `lfm3_q8p_moe.hpp` (new), `lfm3_graph.hpp`, `test_lfm3_q8p_moe_{cpu,gpu}.cpp`, `bench_lfm3_wave1.py`, plus minimal stubs in the 3 CI-registered `test_lfm3_*.py` fixtures.
- Defaults shipped: **`B70_LFM3_Q8P_MOE=1`**, **`B70_LFM3_Q8P_MOE_DPAS=0`** (opt-in — raw `Q8_0` XMX beat 2-plane DPAS live on `P2048` `M=256`!), **`B70_LFM3_Q8P_EMB=0`** (opt-in — preserves strict Lossless tied `lm_head` arithmetic; Lossless refuses `tied_emb_q8p_`).
- Global rollback switches honored: `B70_Q8_PLANAR=0`, `B70_MOE_XMX=0`, `B70_XMX_PREFILL=0`.

## Standalone Gates & Audits
- `test_lfm3_q8p_moe_cpu` (`-O2` + ASan/UBSan, `-Wall -Wextra -Werror`): **`CHECKS=1670 FAILURES=0`**.
- 3 CI-registered LFM3 CPU tests: **`3/3 PASS`**.
- Decoupled AOT `test_lfm3_q8p_moe_gpu` (`intel_gpu_bmg_g31`): **`images=4 kernels=13 spills=0 priv=0 tb=0`**, **`GPU_LFM3_Q8P_MOE PASS checks=104 failures=0 skipped=0`**, `NEW_FAULTS=0`.
  - Repack `byte_diff=0 roundtrip_diff=0`; Embed `word_mismatches=0` (incl. raw `-0.0f`); Exact FP32 MoE `M=1..257` **`word_mismatches=0 max_ulp=0 relL2=0`**.
  - 2-plane `s8` INT8 DPAS `M=8,16,256`: **`relL2=3.19e-5`** (`12.5×` better than `4e-4` bar, `nonfinite=0`).
  - Standalone cold-DRAM `M=1` exact `0.138 ms/L (290.0 GB/s)` / warm `0.077 ms/L (523.1 GB/s)`; `M=256` exact `7.572 ms/L` vs DPAS **`2.072 ms/L (309.7 GB/s, 3.654× cold / 3.731× warm)`**.
- Dual audits: Carbon Pro `9f4992da` (`PASS_WITH_FIXES 0/2/5`) + Codex Astra 6.3 `high` initial (`BLOCK 0/10/9`) & re-audit (`0/4/6`, 7/10 P1s fixed; DPAS default flipped `false`, `tied_emb_q8p_` Lossless refusal added, timeout abort added; raw `B70_LFM3_Q8P_MOE=0` inherits `xe2_gemv.hpp:15644-15653` `exact_fp32` XMX quirk).
- **`ocloc 26.44` `256-GRF` OpenCL C Side-Probe (`GO`):** Direct OpenCL C `-cl-intel-256-GRF-per-thread` / `-cl-intel-enable-auto-large-GRF-mode` emits **`grf_count: 256`, `0 B` spill, `PTMB=false`** (vs `128 GRFs`, `5,504 B` spill default, and `icpx 2026.3.0` ESIMD `grf_size<256>` still capped at `128 GRFs` with `2,624 B` spill). Recorded in `playbook/hardware/intel-bmg-g31.md` (`ocloc` prints spill warnings on **stdout**).

## Live Card-0 Results (`LFM2.5-24B-A2B-Q8_0` & `LFM2.5-2.6B-Q8_0`, `--kv f16`, `TOTAL_NEW_GPU_FAULTS=0`)
| Section | Arm 0 (raw `Q8_0`) | Arm 1 (`Q8_0_P` MoE) | Ratio (`1/0`) | Parity / Notes |
|---|---|---|---|---|
| `abba_lossless` (`P2048`) | `246.70 tok/s` (`8,302 ms`, `MOE_XMX=0`) | **`511.00 tok/s` (`4,008 ms`)** | **`2.0713×`** | `token_sha_equal=True` (`445c2d1307adce77`) |
| `abba_lossless` (`D64`) | `77.98 tok/s` | **`82.23 tok/s`** | **`1.0545×`** | `dpas=off`, `q8p_emb=off`, `23.81 GiB` |
| `abba_balanced` (`P2048`, `DPAS=1`) | **`1,101.80 tok/s` (`1,859 ms`, `MOE_XMX=1`)** | `1,023.05 tok/s` (`2,002 ms`) | `0.9285×` | `token_sha_equal=True` (`445c2d1307adce77`); **shipped default `DPAS=0` keeps `1,101.8`!** |
| `abba_balanced` (`D64`, `DPAS=1`) | `77.93 tok/s` | **`82.23 tok/s`** | **`1.0552×`** | `exact` `M=1` kernel wins `+5.5%`! |
| `sanity_26b` (`LL` / `Bal`) | `1392.4 / 89.68` · `1392.3 / 89.68` | `1394.0 / 89.66` · `1393.2 / 89.62` | `1.001× / 1.000×` | `token_sha_equal=True` (`c476d95570196636`) |
| `Muse UD-Q5_K_XL` smoke | — | `25.31 tok/s` (`20.76 GiB`) | — | Clean Python `fib`, `NEW_FAULTS=0` |

- `coherence:prose`: `flag0_ok=True flag1_ok=True sim=1.000 exact=True`.
- `coherence:code`: both `flag=0` (`0.173`) and `flag=1` (`0.136`) tripped the `<0.25` distinct-word heuristic on raw un-templated `--prompt` (no chat template applied).

## HUGE `B70_PROF=1` Discovery — Next Wave Target (`HD=64` Attention!)
| Bucket | Prefill `flag=0` (`ms/step`) | Prefill `flag=1` (`DPAS=1`) | Decode `flag=0` (`ms/step`) | Decode `flag=1` (`ms/step`) |
|---|---:|---:|---:|---:|
| **`attention` (`10` `HD=64` layers!)** | **`154.964` (`66.56%`)** | **`157.933` (`62.98%`)** | **`6.981` (`37.22%`)** | **`6.954` (`37.53%`)** |
| `moe_ffn` (`38` layers) | `53.109` (`22.81%`) | `67.944` (`27.09%`) | `3.860` (`20.58%`) | **`3.285` (`17.73%`, `-14.9%`!)** |
| `shortconv` (`30` layers) | `12.274` (`5.27%`) | `12.251` (`4.89%`) | `3.123` (`16.65%`) | `3.299` (`17.80%`) |
| `moe_router` (`38` layers) | `2.244` (`0.96%`) | `2.304` (`0.92%`) | `1.768` (`9.43%`) | `1.754` (`9.47%`) |
| `lm_head` (`278.5 MB`) | `0.062` | `0.063` | `0.482` (**`578 GB/s`!**) | `0.482` |

- **Wave-LFM2 ROI:** Those `10` `HD=64` attention layers consume **`1,263 ms` (`63%`) of `P2048`** and **`6.95 ms/tok` (`37.5%`) of `D64`** for just `2K` ctx! Fixing `HD=64` attention unlocks **`~2×–3×` E2E prefill + `~1.6×–2.2×` E2E decode** on `LFM2.5-24B-A2B-Q8_0` (and likely `LFM2.5-2.6B-Q8_0` too!).
