# Wave-66 — `#716` LiquidAI 328M DSpark MVP on `LFM2.5-24B-A2B Q8_0` (1× B70, `AL=4.53`, `100%` Lossless Parity, `0/0/0` Spills)

- **Date (UTC):** 2026-12-29
- **models:** opus=W66 kimi=W66 astra=W66 carbon=W66
- **playbook:** no-change(verified Gate 0 GGUF NeoX split-half RoPE permutation and standalone RetryManager-safe DSpark MVP on lfm3_tu.o)
- **Card / Driver / Binary:** Card 4 (`0000:a3:00.0`), staged NEO `26.44`, unified `b70_engine` SHA-256 `53ecad64079b567360e96624a441b5d4aa0a7f192b7c4aa86d62303309a2133f` (`.ze_info --baseline`: `images=71, kernels=6355, spills=6 (+0), priv=19 (+0), tb=31 (+0), new_or_changed=[]`)
- **Status:** **`PASS` (correctness/parity/VRAM/acceptance MVP complete; `#716` kept OPEN for Wave-67 kernel speed optimization)**
- **TOTAL_NEW_GPU_FAULTS:** `0` (`DMESG_FAULT_DIFF=CLEAN`)
- **License (`lfm1.0`):** LiquidAI LFM Open License v1.0 — personal research and evaluation use only; **NOT** an unrestricted/OSI-approved OSS license. Weights are never redistributed.

## Verified Gate 0 Catch

Comparing `LiquidAI/LFM2.5-24B-A2B-DSpark-GGUF` (`LFM2.5-24B-A2B-DSpark-F16.gguf`, `663,691,296` B, SHA-256 `0cd847ca…1a0f`) against safetensors (`e052e5b1`) proved LiquidAI's GGUF conversion **already permuted** `blk.*.attn_q.weight` (`L1=1.62e-12`), `blk.*.attn_k.weight` (`L1=1.25e-12`), `blk.*.attn_q_norm.weight` (`L1=0.0`), and `blk.*.attn_k_norm.weight` (`L1=0.0`) from interleaved → **standard NeoX split-half RoPE** `(x[d], x[d+32])` (`head_dim=64`, `theta=1e7`). Target tap layers GGUF `[3,11,19,27,35]` map to 0-indexed `{2,10,18,26,34}`.

## Live Card-4 ABBA Results (`--kv f16`, greedy `temp=0`, fresh process per arm)

### `P2048` 5-Prompt Mean (`code`, `math`, `prose`, `tool`, `long_edit`; `gen=192`, `ctx=20480`)

| Block | Mode | Req P | Eff P | Candidate | Control dec tok/s | Cand dec tok/s | Dec speedup | Comp tok/s ratio | AL | Lossless exact | Prefix agr | SHA match | Pass |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---|---|
| `b001_lossless_P2048_dspark_s7` | lossless | 2048 | 2048 | `dspark_s7` | 143.8929 | 132.2370 | 0.9190x | 0.9199x | 4.5337 | True | 1.0000 | True | PASS |
| `b002_lossless_P2048_lookup_5` | lossless | 2048 | 2048 | `lookup_5` | 143.9269 | 158.9289 | 1.1042x | 1.1039x | n/a | True | 1.0000 | True | PASS |
| `b003_balanced_P2048_dspark_s7` | balanced | 2048 | 2048 | `dspark_s7` | 147.8652 | 129.6929 | 0.8771x | 0.8780x | 4.3676 | False | 0.5979 | False | PASS |
| `b004_balanced_P2048_lookup_5` | balanced | 2048 | 2048 | `lookup_5` | 147.8815 | 158.1044 | 1.0691x | 1.0688x | n/a | False | 0.5979 | False | PASS |

### `P16K` `code` Sanity (`gen=128`, `ctx=20480`)

| Block | Mode | Req P | Eff P | Candidate | Control dec tok/s | Cand dec tok/s | Dec speedup | Comp tok/s ratio | AL | Lossless exact | Prefix agr | SHA match | Pass |
|---|---|---:|---:|---|---:|---:|---:|---:|---:|---|---:|---|---|
| `b001_lossless_P16384_dspark_s7` | lossless | 16384 | 16384 | `dspark_s7` | 88.6611 | 48.3025 | 0.5448x | 0.5448x | 3.9688 | True | 1.0000 | True | PASS |
| `b002_balanced_P16384_dspark_s7` | balanced | 16384 | 16384 | `dspark_s7` | 116.8375 | 48.9181 | 0.4187x | 0.4187x | 3.9688 | True | 1.0000 | True | PASS |

### VRAM Fit (`1×` Arc Pro B70 `32 GiB`, `--kv f16`)

- `ctx=20480` target-only: **`23.80 GiB`**
- `ctx=20480` + DSpark `spec=7`: **`24.65 GiB`** (`+0.85 GiB`)
- `ctx=32768` + DSpark `spec=7`: **`24.78 GiB`** (`draft_mib=999.1 MiB`, `~6.7 GiB` free)

## `B70_PROF=1` Breakdown & Wave-67 Speed Target

Why MVP speed is `0.92×` at `P2048` and `0.54×` at `P16K` despite **`AL=4.53` (`P2048`) / `3.97` (`P16K`)**:

| Bucket | Lossless Decode (`ms/step`, `%`) | Balanced Decode (`ms/step`, `%`) | Lossless Prefill 28 tok (`ms`) |
| --- | ---: | ---: | ---: |
| `moe_ffn` (verify `M=8`) | `19.259` (`55.62%`) | `19.716` (`56.45%`) | `55.573` |
| **`dspark_draft`** | **`8.547` (`24.68%`)** | **`8.266` (`23.67%`)** | — |
| `shortconv` | `2.084` (`6.02%`) | `2.596` (`7.43%`) | `24.347` |
| `lm_head` | `1.129` (`3.26%`) | `0.549` (`1.57%`) | `3.676` |
| `attention` | `1.009` (`2.91%`) | `1.171` (`3.35%`) | `10.980` |
| **`dspark_commit`** | `0.586` (`1.69%`) | `0.594` (`1.70%`) | **`3.811` (`136 µs/tok`)** |
| `moe_router` | `0.527` (`1.52%`) | `0.580` (`1.66%`) | `36.271` |
| `dense_ffn` | `0.465` (`1.34%`) | `0.454` (`1.30%`) | `1.515` |
| `moe_residual` | `0.336` (`0.97%`) | `0.344` (`0.99%`) | `0.339` |
| `dspark_tap` / `embed` | `0.024` / `0.006` | `0.025` / `0.005` | `0.027` / `1.216` |
| **Total** | **`34.626`** | **`34.928`** | **`171.286`** |

**Wave-67 concrete targets (keep `#716` open):**
1. Replace `Gpu::linear` (currently reloads F16 weights per row!) with multi-row tiled FP16/BF16 XMX or weight-reusing GEMV → slashes `dspark_draft` (`8.55 → ~1.5 ms`) and `dspark_commit` (`P2048` ~`280 ms → ~3 ms`, `P16K` ~`2.2 s → ~20 ms`).
2. Fuse/tile `MarkovTile` (currently reloads `markov_w2` `Q=7×`, ~`455 MB`) and optimize `AttentionTile` for `16K` draft KV.
3. Profile & optimize `Lfm3` `moe_ffn` `M=8` verify (`19.26 ms/step` = `55.6%`).

## Verification & Cross-Model Audits

- **Track A (`Codex Astra 6.3` `xhigh` FAST):** `lfm3_dspark_core.hpp`, `lfm3_dspark.hpp`, `test_lfm3_dspark_{cpu,gpu}.cpp` (11 RetryManager-safe kernels, zero `getenv()`).
- **Track B (`Claude Opus 5.6` `high`):** wired `lfm3_graph.hpp`, `lfm3_tu.cpp`, `b70_engine.cpp` (`+254/-24`).
- **Track C (`Kimi K3.2 Flash` `high`):** `bench_lfm25_dspark_abba.py` (`156/156` `--self-test` checks).
- **Audits:** `Carbon Pro` audited Track A (`PASS` `0/0/6`) + Track C (`PASS_WITH_FIXES` `0/5/5` → all 5 P1 + 3 P2 fixed by Kimi). `Astra 6.3` `xhigh` FAST audited Track B (`0/1/4` → P1 transactional `commit_taps` before `launch_commit_conv_states` + `dspark_state_dirty_` latch + 3 P2 CLI fixes applied).
- **Standalone Card-4 GPU oracle:** `test_lfm3_dspark_gpu --gguf` (`-fp-model=precise -ffp-contract=off -foffload-fp32-prec-div -foffload-fp32-prec-sqrt -Wno-overriding-option`): `bit-exact synthetic PASS`, `dense synthetic PASS`, `GGUF PASS`, `15` kernels `0/0/0`, `DMESG_FAULT_DIFF=CLEAN`.
- **CPU / static / CI:** `test_lfm3_dspark_cpu` ASan+UBSan+LSan `71,089` (real GGUF) / `70,876` (`--skip-gguf`), `test_b70_engine_cli_flags` `13/13`, `test_lfm3_shortconv_and_dense_safety` PASS, `env-check --strict-allowlist` `89/0/0`, `lfm3_dspark_{core,}.hpp` `--no-allowlist` `2/0/0`. Registered in `.github/workflows/repository-hygiene.yml`.
