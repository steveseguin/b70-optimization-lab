# Scout 1 + Scout 3 Multi-Track Wave (`steve-b70s`)

- **Date:** 2027-01-02 (UTC)
- **Host:** `steve-b70s` (Intel Arc Pro B70 BMG-G31, `icpx 2026.3.0`, `ocloc 26.44.40734.11`)
- **Base commit:** `e9ae80187f9f84b395fd7eac7f640869c18facbe`
- **models:** `opus=claude-opus-5-6(high,1b+3b) kimi=k3.2-flash(high,1a+1c) astra=gpt-6.3-astra(xhigh,ro-audit-v1+v2b) carbon=gemini-4-carbon-pro(4x-ro-audit+2x-verifiers+6x-next-scouts)`
- **playbook:** `no-change` (disjoint non-`deepseek41` tracks; zero edits to `deepseek41_*`, `mla_moe_tu.cpp`, `hybrid/`, or PR #539 block)

## Binary & `.ze_info` Gate
- **Installed binary (atomic dual-install):**
  - `/tmp/b70-engine-build/b70_engine`
  - `arcane/build/b70_engine`
  - `~/.local/bin/b70_engine`
  - **SHA-256:** `728e72f8018e543123fb03d180f193b92242eddf9d25c1e76c6b1a7aff293a44`
- **`.ze_info` vs `/tmp/v212_rel/zeinfo_base.json` (`0db812d9...`):**
  - `images=76 (+0)`, `kernels=6643 (+26)`, `spill_kernels=19 (+0)`, `private_kernels=17 (+0)`, `thread_buffer_kernels=42 (+0)`, **`new_or_changed=0`**

## Tracks Shipped (12 modified + 5 new test files)

### Track 3A — MiniCPM-o 5.5 1080p ViT (`> 5.0+ FPS`, `qwen35_tu.o`)
- **File:** `arcane/src/models/minicpmo_vision.hpp`
- **Changes:** `QkvPrepack72Kernel` `PF_DIST=0` (`-2.53 ms` cold-L2, `0-bit-exact`), local `matmul_raw_f16_in_minicpmo` (`vit::Activation`; `narrow MT=2, wg=2x4, PF=2` for `n<=264 && rows<=1152`; `PF_DIST=0` for `cols<=1152` or `>4304`), Balanced `LayerNormF16EsimdKernel` (`cols==1152`, 1 thread/row, 0 SLM, 0 barriers, exact `/ float(C)`, `es::sqrt_ieee`; Lossless kept on FP32 `LayerNormKernel`).
- **Live Card-0 ABBA (`vs 62e9bf66...`, `dmesg 349 -> 349 DELTA=0`):**
  - `BAL vis_1080p_ocr_cap9`: ViT **`87.50 -> 79.50 ms (-8.00)`**, E2E **`203.09 -> 195.17 ms`**, **`4.92 -> 5.12 FPS`**, 16-tok `5c4981362edb358a` **`BIT-EXACT`**
  - `BAL vis_1080p_photo_cap9`: ViT **`89.00 -> 80.00 ms (-9.00)`**, E2E **`204.68 -> 196.00 ms`**, **`4.89 -> 5.10 FPS`**, 16-tok `0c95f70b450d0570` **`BIT-EXACT`**
  - `BAL vis_720p_ocr_cap9`: ViT **`71.00 -> 64.00 ms (-7.00)`**, E2E **`162.08 -> 155.55 ms`**, **`6.17 -> 6.43 FPS`**, 16-tok `23cc31cc724d0b30` **`BIT-EXACT`**
  - `BAL vis_448_ocr_cap9`: ViT **`11.00 -> 10.00 ms (-1.00)`**, E2E **`50.62 -> 49.47 ms`**, **`19.75 -> 20.21 FPS`**, 16-tok `5c4981362edb358a` **`BIT-EXACT`**
  - `LL vis_1080p_ocr_cap9`: ViT `171.50 -> 172.00 ms`, E2E `367.71 -> 367.99 ms`, `2.72 -> 2.72 FPS`, 16-tok `5c4981362edb358a` **`BIT-EXACT`**
  - `B70_PROF=1 vit_gpu_ms` (`1080p ocr`): steady **`78.46–79.13 ms`** (down from `86.16–86.46 ms`).
  - `test_ln_parity` (Card 0): `1057` rows / `1,217,664` elems, `diffs=166`, `max_abs=0.00195312`, `max_ulp=1` (normal rows).
  - `test_minicpmo_w75m5l_contracts_cpu.py`: **`4/4 OK`**.

### Track 1B — bartowski Qwen4 Mixed Gate/Up L0 (`qwen4_tu.o`)
- **Files:** `arcane/src/models/qwen4_graph.hpp`, `arcane/tests/test_qwen4_mixed_gu_cpu.cpp`, `arcane/tests/test_qwen4_mixed_gu_gpu.cpp`
- **Changes:** 14 supported `dot_row_sg<T>` types, skips planar repack, local 2-stage `StageKernel` (`14+14`, 0 extra VRAM), all 3 MoE dispatch sites guarded (`launch_moe_down_reduce` runs once). Hardened with `ge_ti->ne[0..3]` + `ue_ti->ne[3]==1` and `de_ti.ne[0..3] == [expert_ff_len, n_embd, expert_count, 1]` load-time validation, `exact_fp32` including `QualityMode::Lossless`, and `DeviceMem` queue-wait/allocation ordering (`got`/`one` declared before `DeviceMem`).
- **Verification:** `test_qwen4_mixed_gu_cpu` **`472` checks PASS**; Card-0 `test_qwen4_mixed_gu_gpu` **`8/8 PASS`** (`bit_diff=0`, `nonzero_skipped=0`, `canary=ok`, `max_err <= 4.610e-07`, `DMESG_FAULT: 0 -> 0 DELTA=0`).

### Track 1C — `inkling2_loop` 24-Block Wide-Batch (`inkling2_tu.o`)
- **Files:** `arcane/src/models/inkling2_wide.hpp`, `arcane/tests/test_inkling2_loop_wide_cpu.cpp`, `arcane/tests/test_inkling_k18_and_vram_cleanup.py`
- **Changes:** All 6 `loop_alias` fixes, pure helpers in `b70::ink_wide_loop_detail` (`B70_INK_WIDE_LOOP_DETAIL_ONLY`), `meta_prefix`/`alt_prefix` `context_length` fallback when missing or `<= 0`.
- **Verification:** `test_inkling2_loop_wide_cpu` **`PASS: 311 checks`** (ASan+UBSan `-Werror`); `test_inkling_k18_and_vram_cleanup.py` **PASS**.

### Track 1A — GLM-4.7-Flash Chat + `\p{N}{1,3}` + `ignore_merges`
- **Files:** `arcane/include/loaders/tokenizer.hpp`, `arcane/serve/universal_server.py`, `arcane/serve/test_universal_server.py`, `arcane/tests/test_glm4_tokenizer_cpu.cpp`
- **Changes:** Exact HF `chat_template.jinja`, `\p{N}{1,3}` + `ignore_merges=true`, `eos_token_id=[154820, 154827, 154829]`, single-token lookup under `is_glm4_arch() && parse_special` preserving `add_bos`/`add_eos`, trimmed `reasoning` check, shared `_is_glm4_model(arch, model_name)` across `_resolve_thinking()`, `ToolPrompt.prepare()` (passing `model_name` at both call sites, single `<tool_response>` wrapping), `format_chat_segments()`, and `/apply-template` GLM-4 suffix-strip regex.
- **Verification:** `GLM4_TOKENIZER_CPU_PASS checks=86 fails=0`; `test_universal_server.py` **`216/216 OK` (`4.074s`)**.

### Track 3B — `#819` Inkling Same-Slot FP16 Prefix Reuse (`inkling2_tu.o` + CLI + Server)
- **Files:** `arcane/src/models/inkling2_cache.hpp`, `arcane/src/models/inkling2_graph.hpp`, `arcane/src/models/inkling2_tu.cpp`, `arcane/src/models/model_factories.hpp`, `arcane/tools/b70_engine.cpp`, `arcane/serve/universal_server.py`, `arcane/tests/test_inkling2_same_slot_wire_819_cpu.cpp`
- **Changes:** Opt-in behind `INK_SAME_SLOT=1` (default off); monotonic `vmm_alloc_gen_`, `va_tags[16]`, mutual-exclusivity admission under `INK_SNAP_MAX_MB=1024`, `DrainOnThrow` in `rewind_on_live_kv()`, `sync_after_prefill` in `b70_engine.cpp:1573`, `@@CAP keep_prefix=1` without falsely emitting `cancel=1`. Hardened `universal_server.py` so `supports_keep_prefix=True && supports_cancel=False` gates `on_tx_id`, guards `_send_cancel_tx()`, uses `self._drain_timeout`, and drains without writing `b"X\n"` on both `KP` and `G`/`G2`.
- **Verification:** `test_inkling2_same_slot_wire_819_cpu` **`PASS (1832 checks)`**; `test_inkling2_same_slot_prefix_reuse_819_cpu` **`PASS (14860 checks)`**; `KeepPrefixWithoutCancelTest` **`2/2 OK`** (part of `216/216`).

## Audits & Checks
- **4× Carbon Pro Track Audits:** `#1 (1C+3A): PASS 0/0`, `#2 (1B): PASS 0/0`, `#3 (1A): 0/3 -> FIXED`, `#4 (3B): 0/2 -> FIXED`.
- **Codex Astra 6.3 (`xhigh`, read-only):** v1 `FAIL 0/4/6` (all 4 P1s + 5 P2s fixed) → v2b `FAIL 0/2/5` (`qwen4_graph.hpp:3315` `de_ti` & `ne[3]==1` P1 fixed, `universal_server.py:10790` `keep_prefix=1 cancel=0` P1 fixed, `test_qwen4_mixed_gu_gpu.cpp:285` P2 fixed, `ToolPrompt.model_name` + single `<tool_response>` + `/apply-template` regex P2s fixed).
- **Carbon Pro Verifiers:** `#1 (55e86e06)` caught the 3 Python P1s (all fixed); `#2 (2a721511)` **`PASS (0 P0 / 0 P1 / 0 P2)`** on all production edits (`qwen4_graph.hpp`, `test_qwen4_mixed_gu_gpu.cpp`, `universal_server.py`); test mock tightened and `216/216 OK`.
- **PR #539 No-Touch Zone (`universal_server.py`):** `OLD=0dd155e26657060e`, `SHIFT=+69`, `MATCH=True`.
- **Forbidden files:** `ZERO_FORBIDDEN_FILES_TOUCHED`; `COLON_PATHS_COUNT=0`.

## Documented Deferred P2s
1. Dynamic-pack `InkOps` forwarding (`inkling2_wide.hpp`).
2. C++ `tokenizer.hpp` `deepseek2` + GLM-4 alias (`Tokenizer` does not carry `model_name`).
3. C++ `tokenizer.hpp:1193` Unicode-aware whitespace trimming vs Python `strip()` (e.g., U+3000).
4. `b70_engine.cpp:1573` `(void)b70::serve::sync_after_prefill(...)` discarded return value (safe on mismatch, matches L1604).
5. MiniCPM-o 5.5 Balanced intermediate FP16 LayerNorm diff note (`max_ulp=1` normal rows; Lossless stays on FP32 `LayerNormKernel`).
