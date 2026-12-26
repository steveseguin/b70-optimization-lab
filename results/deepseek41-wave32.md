models: opus=W32 kimi=W32 astra=W32 carbon=W32

# DeepSeek-V4.1 Wave-32 `s64` (`--slots 64` via `2×32` slicing) live gate

- Overall gate: **PASS** (live runner `ok=True`, elapsed `727.4 s`).
- Model: `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/UD-IQ2_XXS/DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS-00001-of-00006.gguf` + engram `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/engram/DeepSeek-V4.1-Flash-1214-engram-MXFP8.gguf_file` + drafter `/mnt/fast-ai/llm-models/unsloth-DeepSeek-V4.1-Flash-1214-GGUF/dspark-DeepSeek-V4.1-Flash-1214-Q8_0.gguf`.
- New binary: `/home/steve/b70-optimization-lab/arcane/build/b70_engine` (`sha256=6600cc3c0c56374bc5f9b088e1fba7c9c3f619d697c088950d4a10a689c87153`).
- Baseline binary: `/tmp/w31_b70_engine.bak` (`sha256=92d8ee61967bad15f33643c1e8b0c59662c05af10ab99de53c6a0f512ee69ca1`).
- Cards/topology: `0,1,2,3,4,5` (6× B70 EP=6). Wide `--slots 32/64` run without DSpark (`--draft` requires `--slots 1`). FP4 KV is lossy and is never presented as lossless or 0-ULP; no context points are extrapolated or interpolated.

## (a) `wide64_reject`: `B70_DSV41_WIDE64=0 --slots 64 --ctx 4096`

- Exit code: `2` (`exited_nonzero_cleanly=True`, `wall_s=0.16`). Clear error message: `True` -> gate **PASS**.
- `--help` with inherited `os.environ` / `LD_LIBRARY_PATH`: `rc=0`, advertises `--slots`: `True`.
- stderr tail: `ERROR: deepseek41 supports --slots 1..32 (got 64; B70_DSV41_WIDE64=0)`

## (b) `s32_control`: `--slots 32 --ctx 4096` Balanced NEW vs `/tmp/w31_b70_engine.bak`

| KV | BASE agg tok/s | NEW agg tok/s | Ratio NEW/BASE | Zero regression | Exact slots | `@@READY kv=` matches |
|---|---:|---:|---:|:---:|:---:|:---:|
| f16 | 715.04 | 715.58 | 1.0008× (+0.08%) | PASS | 32 / 32 | PASS/PASS |
| fp4 | 715.00 | 711.71 | 0.9954× (-0.46%) | PASS | 32 / 32 | PASS/PASS |

- All `s32_control` arms pass (32/32 exact greedy slot traces and zero decode regression): **PASS**.

## (c) `s64_shared`: `--slots 64` Balanced shared-prefix `WC` + `W 64`

| Arm | KV | Ctx | Slots OK | `@@READY kv=` | `@@READY` kv matches | VRAM (GiB) | min_free (GiB) | WC wall (s) | WC tok/s | W64 median ms | Decode agg tok/s | Speedup vs `s32_control` |
|---|---|---:|:---:|:---:|:---:|---:|---:|---:|---:|---:|---:|---:|
| f16_ctx4096 | f16 | 4096 | 64/64 (64/64) | f16 | PASS | 160.45 | 4.649 | 21.730 | 1602.21 | 70.117 | 912.76 | 1.2756× (+27.56%) |
| fp4_ctx4096 | fp4 | 4096 | 64/64 (64/64) | fp4 | PASS | 159.44 | 4.868 | 22.002 | 1582.40 | 70.275 | 910.71 | 1.2796× (+27.96%) |
| fp4_ctx16384 | fp4 | 16384 | 64/64 (64/64) | fp4 | PASS | 160.61 | 4.614 | 21.967 | 1584.92 | 70.233 | 911.25 | 1.2804× (+28.04%) |

- All three `s64_shared` arms complete 64/64 slots with matching `@@READY kv=`: **PASS**.

## (d) `s64_indep`: `--slots 64 --ctx 4096 --kv fp4` (64 distinct independent prompts)

- Distinct prompts: `64`, slots completed: `64/64` (`64/64`).
- Aggregate decode throughput: `920.56 tok/s` (W64 median step `69.523 ms`), VRAM `159.44 GiB`, min_free `4.868 GiB`, gate `PASS`.

## (e) `slots1_parity`: `slots=1` Balanced & Lossless NEW vs baseline (0-ULP)

- Balanced: **ALL 4/4 EXACT 0-ULP**; Lossless: **ALL 4/4 EXACT 0-ULP**.

| Mode | code | math | prose | P2048 |
|---|---|---|---|---|
| Balanced | PASS | PASS | PASS | PASS |
| Lossless | PASS | PASS | PASS | PASS |

## Kernel `zeinfo` & safety / faults

- `zeinfo` sha256 `6600cc3c0c56374bc5f9b088e1fba7c9c3f619d697c088950d4a10a689c87153`, images `64`, kernels `5872`, `spills=6` (target `<=6`), `private_kernels=21` (target `<=21`), `thread_buffer_kernels=33` (target `<=33`), `new_or_changed` count `0` (target `0`).

- `WARN` lines total across recorded servers: `0` (unexpected: `0`, gate requires `0` unexpected).
- `TOTAL_NEW_GPU_FAULTS` (`journalctl -k --since <campaign start>` delta): `0` (gate requires `0`).
- `dmesg` fault delta: `None` (`None` when `kernel.dmesg_restrict` restricts unprivileged `dmesg`).
- Stderr GPU fault signature count across recorded servers: `0` (gate requires `0`).
