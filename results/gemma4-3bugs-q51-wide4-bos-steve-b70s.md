# Wave `[steve-b70s-gemma4-3bugs-q51-wide4-bos]` — Gemma-4 26B-A4B `Q5_1` (`type 7`) + `--wide-bench 4` Parity + CLI BOS (`steve-b70s`)

- **Verdict:** **`PASS`** (all 3 Dell T2 clean-room Win11 bugs reproduced live before fix and verified fixed live on Card 0; `0` new spills/private/thread_buffer; `0` new GPU faults; Astra v3 `PASS-with-notes 0/0/1`)
- **models:** `opus=5.6(high,root-cause+impl) kimi=none astra=6.3-xhigh(v3:PASS-with-notes-0/0/1) carbon=none(28h-conservation)`
- **Host / GPU:** `steve-b70s`, `Intel Arc Pro B70 (BMG-G31, card 0)`, `icpx 2026.3.0`, `ocloc 26.44.40734.11`
- **Base Commit:** `644070b107`
- **Dual-Installed Binary SHA-256:** `e7b86006637a4498b3a9b88148d2480c3144092ed9560c65f13b82ee8fa6defd` (`arcane/build/b70_engine` == `~/.local/bin/b70_engine` == `/tmp/b70-engine-build/b70_engine`)
- **`.ze_info` Gate (`--baseline /tmp/v212_rel/zeinfo_base.json`):** `images 76 -> 76 (+0)`, `kernels 6604 -> 6605 (+1)`, `spills 19 -> 19 (+0)`, `private_kernels 17 -> 17 (+0)`, `thread_buffer_kernels 42 -> 42 (+0)`, `spill_kernels_delta=[]`, `q5_1_spills=[]` (**`PASS`**)
- **`dmesg` GPU Fault Delta:** `26 -> 26` (**`DIFF=0`**, `TOTAL_NEW_GPU_FAULTS=0`)

## 1. Root Causes & Changes

1. **Bug 1 — `FATAL: Unsupported GGML tensor type: 7` (`Q5_1`, 29 `ffn_down_exps` in Unsloth `gemma-4-26B-A4B-it-UD-Q4_K_XL.gguf`):**
   - **Root cause:** `GGML_Q5_1` (type `7`, 32 elements / 24 B: `fp16 d`, `fp16 m`, `uint8 qh[4]`, `uint8 qs[16]`) was missing from `ggml_types.hpp` tables.
   - **Fix:** Added `Q5_1` sizes, name, and host decode to `arcane/include/loaders/ggml_types.hpp`. Added self-contained zero-spill `arcane/src/models/gemma4_q5_1.hpp` (`128 GRF`, no local arrays; `MoeDownReduceKernel` + `GemvKernel` with `size_t` overflow guards in `row_range`, `launch_moe_down_reduce`, `launch_gemv`). Wired in `arcane/src/models/gemma4_graph.hpp` with pre-upload/pre-slice shape validation (`ffn_down_exps` `n_dims==3`, `ne[0..2]` check; `check_q5_1_dense` on `output.weight` both sharded & unsharded, `attn_q`, `attn_k`, `attn_v`, `attn_output`; plus `DevWeight` check in `project()`).
2. **Bug 2 — Bartowski `Q4_K_M --wide-bench 4` deterministic fail (`slot=3 step=6 wide=2717 ref=1509`):**
   - **Root cause:** At `M >= 4`, `moe_stage_allow_xmx` moved MoE gate/up on `Q5_0`-down layers to XMX rounding (diverging from serial `M=1`, while `wide 2` stayed serial); additionally, `run_wide_bench` prefilled the reference prompt as a 4-token chunk without `VerifyScope` while `decode_wide` stepped it tokenwise (`M=1`).
   - **Fix:** Opened `VerifyScope` for `2–8` rows in `Gemma4Graph::forward_wide_batch_masked` (`arcane/src/models/gemma4_graph.hpp`). In `arcane/tools/b70_engine.cpp`, updated `run_wide_bench` to run tokenwise `M=1` reference prompt replay for `gemma4` `B=2..8`, rejected non-greedy sampling flags with `--wide-bench` on `gemma4` before `--print-dispatch` / model load (and post-load defense-in-depth), and preserved a sole configured `bos_id` (`eng.cfg.bos_id >= 0`) during slot diversification.
3. **Bug 3 — CLI `--prompt` omitted Gemma-4 BOS (`id 2`):**
   - **Root cause:** `encode_raw_prompt` encoded without special tokens.
   - **Fix:** In `arcane/tools/b70_engine.cpp`, prepend `tok.bos_id` for `tok.arch == "gemma4"` only when missing (never doubled, matching upstream `llama.cpp` even if `add_bos_token=false`; all other architectures unchanged).
- **Tests:** `arcane/tests/test_gemma4_q5_1_wide4_bos_cpu.py` (`4/4 OK`), `arcane/tests/test_gemma4_p02_wcb_batch_cpu.py` (`3/3 OK`), `arcane/tests/test_b70_engine_cli_flags.py` (`15/16 OK`; 1 pre-existing `--audio`/`--token2wav`/`--tts` mismatch in `test_caller_flags`), standalone Card-0 `/tmp/gemma4_3bugs/test_q5_1_gpu` (`3/3` kernels, `0/0/0` spills/private/tb, `0 differ` across 1.98M decode, dense, MoE down `128×2816×704 M=1,2,4`, rank slices, and extreme/subnormal `d,m`).

## 2. Live Card-0 Before → After Verification

| Check | Model | Pre-Fix Binary (`b70_engine_pre_gemma4`) | Fixed Binary (`e7b86006...`) |
|---|---|---|---|
| Bug 1 load (`Q5_1` `type 7`) | Unsloth `UD-Q4_K_XL` | **`FATAL: Unsupported GGML tensor type: 7`** | Loaded (`16.17 GiB`, `15.90 s`), `--chat`: `76.12 tok/s` |
| Bug 1 `--chat` prose | Unsloth `UD-Q4_K_XL` | Blocked | `"Gravity is the fundamental force of attraction that pulls objects with mass toward one another, governing everything from the falling of an apple to the orbits of planets."` (exact 35-tok match to Bartowski!) |
| Bug 1 `--wide-bench 4` | Unsloth `UD-Q4_K_XL` | Blocked | **`132/132 (100.00%) \| exact_slots=4/4 [EXACT PASS]`** (`201.51 agg tok/s`) |
| Bug 2 `--wide-bench 4` (`gen=32`, ring ON ×3) | Bartowski `Q4_K_M` | **`105/132 (79.55%) \| slot=3 step=6 wide=2717 ref=1509 [DIFF]`** | **3/3 `132/132 (100.00%) \| exact_slots=4/4 [EXACT PASS]`** (`193.43–194.18 agg tok/s`) |
| Bug 2 `--wide-bench 4` (`gen=32`, ring OFF ×3) | Bartowski `Q4_K_M` | Fails identically | **3/3 `132/132 (100.00%) \| exact_slots=4/4 [EXACT PASS]`** (`186.88–187.24 agg tok/s`) |
| Bug 2 `--wide-bench 4 --gen 64` | Bartowski `Q4_K_M` | Fails (`201/260`) | **`260/260 (100.00%) \| exact_slots=4/4 [EXACT PASS]`** (`191.72 agg tok/s`, `47.93 tok/s/slot`) |
| Bug 2 `--wide-bench 2 --gen 64` | Bartowski `Q4_K_M` | Pass | **`130/130 (100.00%) \| exact_slots=2/2 [EXACT PASS]`** (`145.26 agg tok/s`, `72.63 tok/s/slot`) |
| Bug 2 non-greedy `--print-dispatch` | Bartowski `Q4_K_M` | Accepted | **Rejected (`rc=2`)** |
| Bug 3 `--tokenize-only --prompt` | Bartowski `Q4_K_M` | `155122,18899,528,886,13315,236761` (no BOS) | **`2,155122,18899,528,886,13315,236761`** |
| Bug 3 `--tokenize-only --prompt "<bos>..."` | Bartowski `Q4_K_M` | — | **`2,155122,18899,528,886,13315,236761`** (no double-BOS) |
| Bug 3 `--chat` prose | Bartowski `Q4_K_M` | — | **`87.30 tok/s`**, identical 35-tok prose to Unsloth |

- **Note on raw `--prompt` on `-it` checkpoints:** `gemma-4-26B-A4B-it` is instruction-tuned with the `<start_of_turn>` chat template; `--chat` produces crisp prose on both models (raw `--prompt` without BOS looped on token `563` for `"The capital of France is"`, while BOS-prefixed raw `--prompt` matches upstream `llama.cpp`'s tokenization behavior).
- **Audit notes:** Astra v3 (`PASS-with-notes 0/0/1`) noted one P2: sharded attention `check_q5_1_dense` checks slice bounds rather than exact full tensor width for oversized tensors.
