# Muse Glimmer 1.5 30B (`1× Arc Pro B70`) — Wave-2AF Receipt

`models: opus=claude-opus-5-6(impl) kimi=k3.1-pro(proto)+k3.2-flash(runner,receipts) astra=gpt-6.3-astra(high-audit) carbon=pro(scout,audit)`
`playbook: updated(playbook/PATTERNS.md)`

- **Date (UTC):** 2026-12-27
- **Host / GPU:** `steve-b70s`, `1× Intel Arc Pro B70` (BMG-G31, card 0, `32 GiB` GDDR6)
- **Model / Draft:** `unsloth/Muse-Glimmer-1.5-30B-GGUF` (`Muse-Glimmer-1.5-30B-UD-Q5_K_XL.gguf` + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`), `ctx=8192` (except `P32K` safety `ctx=131072 kv=q8_0`)
- **Binary sha256:** `e8367faba9f8dc84524ff58edd98db0d46d839f61717b3f84fd6c5bb63a844c9` (baseline Wave-2AE `bd634b41a1418e0c349923ac2e8c012ecb7ce004f719c5c89023e59fab3d132b`)
- **Structured results:** `results/muse-glimmer-1x-wave2af.json` (raw live data `/tmp/wave2af_live.json`, `.ze_info` diff `/tmp/wave2af_zeinfo_diff.json`, standalone bench `/tmp/w2af_test_bench.log`).

## 1. Changes, Build & `.ze_info`

- **Scope:** **`muse_tu.o` ONLY**:
  - `team_q5_v3()` default `1 -> 0` (Quick Win A: Wave-2AE flagged `Q5_K gate_up` V3 regression).
  - `B70_MUSE_PL_BYPASS` default `0 -> 1` (Quick Win B: `WindowBypassPolicy` enabled by default, `0-ULP` target-verified).
  - Opt-in screened low-bit shadow LM head: `B70_MUSE_DF2_SHADOW_HEAD=0|1|2` (`0` default = off; `1` = `Q2_SYM128` 2-bit shadow; `2` = `Q1_SYM256` 1-bit shadow), plus tuning overrides `B70_MUSE_DF2_SHADOW_BM` (band size) and `B70_MUSE_DF2_SHADOW_CAP` (candidate cap).
- **Build:** `BUILD_RC=0`, `788s` (`6/8` TUs reused via cache/incremental build); `XE-LPG` clean (`icpx -fsycl -fsyntax-only -DB70_XE_LPG`).
- **`.ze_info` (`--baseline` vs Wave-2AE):** `images=64`, `kernels=6032 (+12)`, `spills=19 (+0)`, `private_kernels=17 (+0)`, `thread_buffer_kernels=42 (+0)`, **`new_or_changed=[]`** (`+0/+0/+0` on spill/private/thread-buffer totals — zero new or worsened register-pressure kernels).

## 2. Dual Audit Folds & Verification Tests

- **Codex Astra 6.3 `high`:** `0 P0, 2 P1, 4 P2` — **all folded**.
- **Carbon Pro:** `0 P0, 0 P1, 6 P2` — **all folded**.
- **Test suites:**
  - `test_muse_2af_shadow_head_gpu`: **`1859/1859 PASS`**, **`0/0/0`** spills/private/thread-buffers on its kernels; `BENCH` `checks=293 failures=0`, `GPU_MUSE_2AF_SHADOW PASS`.
  - `test_muse_2ae_policy_bypass_cpu`: **`521/521 PASS`**.
  - `test_muse_2o_ddtree_graft_cpu`: **`3082/3082 PASS`**.

### Standalone Shadow Head Microbenchmark (`output.weight`, `/tmp/w2af_test_bench.log`)

| Format | Footprint | Build time | Shadow vs full Q5_K + top-16 | Top-1 / Top-16 recall (`M=15, α=0.5`) |
|---|---:|---:|---:|---:|
| `Q2_SYM128` (opt; `SHADOW_HEAD=1`) | `357.22 MB` | `5.02 ms` | **`1.933x`** (`996.7 µs` vs `1926.4 µs`; `1.807x` vs `1800.9 µs` logits-only) | **`60/60`** / **`928/960 (96.67%)`** |
| `Q1_SYM256` (`SHADOW_HEAD=2`) | `178.61 MB` | `2.69 ms` | **`2.846x`** (`678.4 µs` vs `1931.1 µs`; `2.658x` vs `1803.6 µs` logits-only) | **`60/60`** / **`918/960 (95.62%)`** |

- `M=8` standalone: `Q2_SYM128` **`1.925x`** (`976.6 µs`), `Q1_SYM256` **`2.925x`** (`646.5 µs`).
- Rescore + merge stage (`rescore + merge` ~`0.149–0.150 ms` with waits): **scattered exact rescore `0.149 ms` vs band-DPAS exact rescore `0.098 ms`** — band-DPAS exact rescore is faster standalone, while the full shadow pipeline still beats full Q5_K + fused top-16 by `1.93x` (`Q2`) and `2.85x` (`Q1`).

## 3. Live Card-0 Verification (`all_pass=true`, `TOTAL_NEW_GPU_FAULTS=0`)

### Quick Win A — `team_q5_v3` default `0` (`--mode lossless --kv f16` plain prefill)

| Prompt | `Q5_V3=1` (Wave-2AE default) | New default (`Q5_V3=0`, run A) | New default (`Q5_V3=0`, run B) |
|---|---:|---:|---:|
| `P4096_prose` prefill | `788.2 tok/s` (`5196.64 ms`) | **`806.7 tok/s` (`5077.40 ms`, `+2.35%`)** | **`803.1 tok/s` (`5100.29 ms`, `+1.89%`)** |
| `P2048_prose` prefill | `806.4 tok/s` (`2539.72 ms`) | **`824.4 tok/s` (`2484.20 ms`, `+2.23%`)** | **`820.3 tok/s` (`2496.59 ms`, `+1.73%`)** |

- **Exactness:** `5/5` SHAs identical across `default_a`, explicit `q5_v3_1` and `default_b` (`code=dfddca5525e4`, `math=6b8fa94bc693`, `prose=2876ef1b54c0`, `P2048_prose=72bbf20b2ce6`, `P4096_prose=e3e04cea2f5e`).

### Quick Win B — `PL_BYPASS` default `1` (`3966`-token `copy` prompt, `gen=248`)

| Mode | `PL_BYPASS=0` tok/s | New default (`PL_BYPASS=1`) tok/s | Default vs `PL0` | Output SHA12 |
|---|---:|---:|---:|---|
| Lossless (`--kv f16`) | `93.511` | `93.252` | `-0.28%` (parity; `0-ULP` exact) | `9291a16f7cf8` (all) |
| Speed | `248.729` | `254.890` | **`+2.48%`** | `9291a16f7cf8` (all) |
| Balanced | `236.567` | `254.814` | **`+7.71%`** | `9291a16f7cf8` (all) |

### Shadow Head `0 / 1 / 2` (`B70_PROF=1`, standard 3-prompt suite `code/math/prose`)

`df2_head+topk` (`sh0` → `sh1` → `sh2`): **`1.84 → 1.00 → 0.67 ms`**; `wall_ms` **`47.5 → 46.6 → 46.3 ms`**.

| Mode | `sh0` mean tok/s (`wall_ms`) | `sh1` mean tok/s (`Δ%`, `wall_ms`) | `sh2` mean tok/s (`Δ%`, `wall_ms`) | `tok/step` `sh0/sh1/sh2` |
|---|---:|---:|---:|---|
| Speed (ABBA `0a/1/2/0b`) | `109.755 / 109.714` (`47.46`) | `110.167` (`+0.38%`, `46.63`) | **`115.958` (`+5.65%`, `46.26`)** | `5.58 / 5.51 / 5.76` |
| Balanced | `114.275` (`47.54`) | **`118.076` (`+3.33%`, `46.61`)** | `113.045` (`-1.08%`, `46.26`) | `5.83 / 5.91 / 5.62` |
| Lossless (`ll_s15`, `math`) | `86.312` | `87.139` (`+0.96%`) | `87.219` (`+1.05%`) | SHA12 `41873888adcf` (`0-ULP` on `0/1/2`) |

- Speed VRAM: `sh0` `22.63 GiB` → `sh1` `22.96 GiB` → `sh2` `22.80 GiB` (compact low-bit shadow table resident; `Q2` `357 MB` / `Q1` `179 MB`).

### 12-Prompt OOD Matrix (`gen=192`, 3 std `code/math/prose` + 9 OOD prompts, `ctx=8192 kv=f16`)

| Mode / Arm | Overall tok/s (`Δ%`) | `std` tok/s (`Δ%`) | `ood` tok/s (`Δ%`) | Notes |
|---|---:|---:|---:|---|
| Speed `sh0` | `116.759` | `102.837` | `121.400` | Baseline (`TOPK=0` shortlist) |
| Speed `sh1` | `119.694` (**`+2.51%`**) | `103.941` (`+1.07%`) | `124.945` (**`+2.92%`**) | OOD beats overall |
| Speed `sh2` | `120.677` (**`+3.36%`**) | `108.298` (`+5.31%`) | `124.803` (**`+2.80%`**) | `code` group `+6.93%` |
| Balanced `sh0` | `118.942` | `107.986` | `122.593` | Baseline |
| Balanced `sh1` | `123.655` (**`+3.96%`**) | `111.793` (`+3.53%`) | `127.609` (**`+4.09%`**) | Best Balanced arm; OOD > std |
| Balanced `sh2` | `120.276` (**`+1.12%`**) | `107.572` (`-0.38%`) | `124.511` (**`+1.56%`**) | OOD still positive |

- **ZERO OOD collapse** on any arm/group (`ood` gains `+1.56%` to `+4.09%` across all four `sh1`/`sh2` rows) — in stark contrast to the closed static-shortlist `TOPK=1` (`49K`) arm from Wave-2AD, which collapsed OOD (`114.11 tok/s` Speed, `107.84 tok/s` Balanced; overall `110.30` Balanced vs `117.45` for `TOPK=0`). Full-vocab low-bit screening + exact candidate rescoring does not overfit a static vocabulary shortlist.
- Speed/Balanced non-lossless arms trade proposal order only (Speed/Balanced are already `--kv` / greedy-lossy or relaxed modes; Lossless stays `100%` `0-ULP` with `41873888adcf`).

### Paired `B70_MUSE_HOST_EMBED=1` + `B70_MUSE_DF2_SHADOW_HEAD=1` (Speed)

- Mean decode **`109.829 tok/s`** (`sh1` without host embed `110.167 tok/s` — within run variance).
- Peak VRAM **`21.64 GiB`** vs `22.96 GiB` for device-embedded `sh1` (**`-1.32 GiB`**), leaving **`10.36 GiB`** headroom under `32 GiB`, **`faults=0`**.

## 4. Safety & Regression Gates

- `q8_p32k` (`ctx=131072 kv=q8_0`, `P32768`, prefill `1769.97 tok/s`): SHA12 **`495989c4e978`**.
- `O mode 0/1/0/2/0` sequence: all five SHAs **`14e42e803951`** (`mode0_a`, `mode1`, `mode0_b`, `mode2`, `mode0_c` bit-identical).
- `code64` SHA12 **`874876ba89b7`**; `cli_391=true` (`cli_rc=0`).
- `failures=[]`, `session_ok=true`, **`TOTAL_NEW_GPU_FAULTS=0`**.
