# Wave 6B Receipt — Step 125 TU Hygiene, `qwen35 wide2` Fail-Fast, Devstral Small 2 24B (`mistral3`), Lossless Wide Split-K Default-On Flip, & Agent-Venus `IQ2_S` Live Smoke (`steve-b70s`)

- **Date:** 2027-01-02 (UTC)
- **Host:** `steve-b70s` (4× Intel Arc Pro B70 `devId=0xe223` BMG-G31, 128 GiB VRAM total, 115 GiB RAM, `icpx 2026.3.0`, `ocloc 26.44.40734.11`, RW `/mnt/raid-models` 3.1T free, `/` 64G free)
- **Base:** `8ee2efeeae` (rebased onto `da11a0b6be`)
- **Models:** `opus=claude-opus-5-6(high,track6b3-mistral3+qwen35-failfast)` `kimi=k3.2-flash(high,step125+cli-tests)` `astra=gpt-6.3-astra(xhigh,ro-audit-v1+v2+v3+v4+v5)` `carbon=gemini-4-carbon-pro(2x-ro-audit)`
- **Final Dual-Installed Binary:** `arcane/build/b70_engine` == `~/.local/bin/b70_engine` == `/tmp/b70-engine-build/b70_engine`
  - **SHA-256:** `e51d438136f60a9bf001558c5c9729d3276ebcb0e995494460eeb25b534151d4`
  - **`.ze_info` vs `/tmp/v212_rel/zeinfo_base.json`:** `images=76 (+0)`, `kernels=6729 (+1: AttnTempScaleKernel, FP32-only)`, `spills=19 (+0)`, `private_kernels=17 (+0)`, `thread_buffer_kernels=42 (+0)`, `new_or_changed=[]`
- **Playbook / Boundaries:** Zero edits to `deepseek41_*`, `mla_moe_tu.cpp`, `hybrid/`, `xe2_ops.hpp`, `device.hpp`, `ze_api_compat.hpp`, or PR #539 no-touch block (`sha256[:16] == 0dd155e26657060e`, `MATCH=True`).

## Summary of Changes
1. **Step 125 — Repository TU-Coupling Hygiene (100% GREEN):**
   - Extracted `HeaderCursor`, `wire_scalar_size`, and `next_prefill_chunk_len` into pure host C++20 header `arcane/include/runtime/host_cache_gguf_policy.hpp` (`namespace b70::hc_gguf`).
   - Updated `arcane/src/models/lfm3_host_cache_policy.hpp` and `arcane/src/models/nemochonk_hc_policy.hpp` to include `"runtime/host_cache_gguf_policy.hpp"` (fixing Carbon Pro audit P0 for `-I arcane/include`-only CI compilation in `.github/workflows/repository-hygiene.yml`).
   - Preserved backward-compatible `b70::lfm3_hc::detail::{HeaderCursor, wire_scalar_size}` and `b70::lfm3_hc::next_prefill_chunk_len` aliases.
2. **`qwen35 wide2` Fail-Fast (`arcane/tools/b70_engine.cpp` + `arcane/tests/test_b70_engine_cli_flags.py`):**
   - Rejects `is_qwen35_family_arch()` (`qwen35`, `qwen35moe`, `minicpmo5_5`, `zyxt`) on `(wide_bench > 0 && !serve) || force_wide` with `RC=2` before `--print-dispatch` and before loading weights (preserving MTP diagnostics).
   - Added `EngineCliTest.test_qwen35_wide_mode_fail_fast` covering all 4 arch names, static & dynamic host builds, `--wide-bench 1/2`, `--wide`, and `--wide --serve`.
3. **Full Devstral Small 2 24B (`mistral3`) Support:**
   - `arcane/include/loaders/gguf.hpp`: `finalize_mistral3_config()` with strict integer/float/string type checks, `block_count` in `1..4096` validated before per-layer vector assigns, `head_dim/rope_dim` even in `2..512`, `rope.scale_linear` fallback, verified `llama.cpp` YaRN `mscale` formula (`factor=48, yarn_log_multiplier=1.0 -> 1.0`), `attention.temperature_scale=0.1` (`length` fallback to `original_context_length=8192`, `offset=0.0f`), and `rope_neox=false`.
   - `arcane/src/models/dense_graph.hpp`: Synthesized YaRN `rope_factors` (`rope_factor_kind_=3`, `ParkedImage` exempt), unconditional rejection of `rope_factors_short/long.weight` and `rope_freqs.weight` on `mistral3`/YaRN, exact `rope_ti` length validation, FP32-only `AttnTempScaleKernel` (zero `double`), non-unit YaRN `mscale` applied to rotated `Q` and `K` before FP16 KV write, compute-skip when `max_pos + offset < length`.
   - `arcane/include/loaders/tokenizer.hpp` & `arcane/serve/universal_server.py`: Tekken chat template (`<s>`, `[SYSTEM_PROMPT]`, `[INST]`, `[TOOL_RESULTS]`, `</s>`, `[AVAILABLE_TOOLS]` after leading system/developer block in O(N), safe `_is_known_part` handling non-string `type` and requiring `"text" in p`), stop ID `</s>`.
   - `arcane/src/engine.hpp`: Added `cfg.arch == "mistral3"` to `dense`; unified `is_prefix_ckpt_eligible_arch()` allowlist across BOTH `build_dense_graph()` and `digest_weights_for_prefix_ckpt()` (keeping `mistral3` excluded on both paths).
   - `arcane/tools/b70_engine.cpp`: `mistral3` dispatch & BOS `<s>` handling (`tok.arch == "mistral3"` preserving `test_gemma4_q5_1_wide4_bos_cpu.py`).
   - `arcane/tests/test_mistral3_cpu.cpp`: New pure-host C++20 unit test exercising real production helpers.
4. **Full-Model Lossless Exactness Gate & `ARC_WIDE_SPLITK_LOSSLESS=true` Default Flip:**
   - Flipped default from `false` → `true` in `arcane/src/models/gemma4_graph.hpp:434` (keeping `RING` FP16 excluded & `=0` opt-out + `ARC_WIDE_SPLITK=0` override intact) and `arcane/src/models/dense_graph.hpp:460`, with updated doc comments and `arcane/tests/test_gemma4_wide_mtp_cpu.py`.

## Live Card-0 Verification (`DMESG 87 -> 87, DELTA=0` on every clean run)
*(One earlier Gemma-4 gate script typo sent `N 32` instead of `G 32` and SIGKILLed `b70_engine` mid-flight, triggering a 1-time `bcs` reset `85 -> 87`; all subsequent clean runs had `DELTA=0`.)*

| Test | Configuration | Result |
|---|---|---|
| `qwen35 wide2` fail-fast (`ajax-base-Q4_K_M.gguf`) | `--wide-bench 2` / `--wide` | **`rc=2` in `0.703s` / `0.690s`**, zero weight load |
| Devstral-24B (`mistral3`) `balanced, f16` | `ctx=4096`, `gen=64` | **`29.71 tok/s`** (`14.28 GiB` VRAM, warm load `11.47s`), coherent prose stopping on `</s>` (tok `2`) |
| Devstral-24B (`mistral3`) `lossless, f16` | `ctx=4096`, `gen=64` | **`29.69 tok/s`**, identical tokens to `balanced` |
| Devstral-24B long-ctx `> 8192` (`AttnTempScaleKernel`) | `prompt=8300`, `ctx=12288`, `gen=32` | **`pf=381.4 tok/s (21.76s)`**, `rc=0` |
| Devstral-24B Lossless Wide Split-K ABBA | `4×2048`, `gen=128` | `A1=58.71` / `A2=58.60` (avg **`58.65`**) vs `B1=46.19` / `B2=46.18` (avg **`46.18`**) → **`1.2700×` (`+27.00%`), `GREEDY_EXACT=True`** |
| Gemma-4 E4B Lossless Wide Split-K ABBA | `4×2048`, `gen=128` | `A1=232.44` / `A2=231.21` (avg **`231.83`**) vs `B1=118.39` / `B2=118.35` (avg **`118.37`**) → **`1.9585×` (`+95.85%`), `GREEDY_EXACT=True`** |
| Gemma-4 E4B Default-On Confirmation (new binary) | `ARC_WIDE_SPLITK_LOSSLESS` **unset** vs `=0` | `unset=228.90 tok/s (17.43 ms)` vs `=0=118.15 tok/s (33.82 ms)` → **`1.9373×`, `GREEDY_EXACT=True`** |
| Gemma-4 E4B K1 `B70_PREFILL_LAYER_SLICE` Parity | `2048`, `gen=32` (`SLICE=2` vs `=0`) | `2442.6` vs `2455.2 tok/s`, **`K1_GREEDY_EXACT=True` (32/32)** |
| Qwen3-4B Lossless Wide Split-K ABBA *(Wave 6A)* | `4×2048`, `gen=128` | **`2.0286×` (`+102.86%`), `GREEDY_EXACT=True` (512/512)** |
| Agent-Venus-35BA3B `IQ2_S` (real weights, `B70_IQ_MOE_FAST` default on) | `lossless`, `mtp=2`, `gen=128` | **`118.05 tok/s`** (`accept=64/124 (51.6%)`, `13.54 GiB` VRAM, coherent text) |

## CPU Tests & Multi-Model Audits
- `python3 -B tools/analyze_arcane_tu_coupling.py --check` → **`RC=0` (`0` boundary violations)**
- `python3 -B tools/test_analyze_arcane_tu_coupling.py` → **`26/26 OK`**
- `test_lfm3_host_cache_think_tail_cpu.cpp` (`-I arcane/include` only, `-Wall -Wextra -Werror`) → **ALL PASSED**
- `test_nemochonk_hc_cpu.cpp` (`-I arcane/include` only, `-Wall -Wextra -Werror`) → **`116,498/116,498 PASSED`**
- `test_mistral3_cpu.cpp` (`-Wall -Wextra -Werror`) → **PASS**
- `test_gemma4_q5_1_wide4_bos_cpu.py` → **`4/4 OK`**
- `test_b70_engine_cli_flags.py` → **`16/17 PASS`** (incl. `test_qwen35_wide_mode_fail_fast`; pre-existing `test_caller_flags` on `--audio/--tts/--token2wav` unchanged)
- `test_universal_server.py` → **`216/216 OK`**
- `pytest test_gemma4_wide_mtp_cpu.py test_qwen35_dense_dpas_and_m2_cpu.py` → **`13 passed, 9 subtests passed`** (incl. `test_wide_splitk_flags_pick_the_kernel` `9/9` ASan/UBSan)
- **Inkling CI CPU scripts (`.github/workflows/repository-hygiene.yml:901-910`):** 5/6 PASS (`short_context_ring`, `snapshot_capture`, `cache_prefix`, `w23c_232_187` `6/6`, `w23d_swa_tail_191` `3/3`). Note: `test_inkling2_w23e_v_waits_184.py` fails locally ONLY on `icpx 2026.3` `-Werror,-Wdeprecated-declarations` for pre-existing `it.barrier(...)` calls in `xe2_depth_mix.hpp`/`xe2_nvfp4.hpp`/`xe2_swa_relpe.hpp`/`xe2_inkling_ops.hpp` (skipped on `ubuntu-latest` CI without `icpx`; clean Wave 7 follow-up).
- **Audits:** Carbon Pro `5697d50d` (caught Step 125 `-I arcane/include` P0, fixed) + `7e588e2b` (`PASS 0/0/4`); **Codex Astra 6.3 (`xhigh`)** v1 `0/5/9` → v2 `0/1/3` → v3 `0/1/3` → **v4 `PASS 0/0/0`**; default-flip **v5 `PASS 0/0/1`** (stale comments fixed).

## Queued Post-Wave-6B Fleet Kits (Received on Disk)
- `early_reduction_and_moe_cost_ref.tar.gz` (`35K`)
- `twincore_cpu_expert_ref.tar.gz` (`36K`)
- `ikc_cross_vendor_vectors.tar.gz` (`409K`)
