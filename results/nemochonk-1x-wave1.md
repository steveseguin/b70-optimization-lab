# Wave-NC1 — `NemoChonk-Nano-95B-A7B-Preview` `UD-Q4_K_XL` Bring-up Receipt (Host-RAM MXFP4 Experts, `mistral_common` v15 Tokenizer, Pilot #2 `xetile16` MXFP4)

- **Host / Device:** `steve-b70s` (`1× Intel Arc Pro B70`, 32 GiB GDDR6, `0000:43:00.0`), **Card 0** only
- **Date:** `Dec 28 (UTC)` (`2026-12-28`) · `git_head = a8ba3524eb71` (working tree at receipt time)
- **Result JSON:** [results/nemochonk-1x-wave1.json](nemochonk-1x-wave1.json) · **`TOTAL_NEW_GPU_FAULTS = 0`** (since `2026-12-28 05:10:52`) · **All smokes `--kv f16 --mode lossless`**
- models: opus=track-a-impl+audit-fixes kimi=track-b-tok+xetile16+audit-fixes+receipt astra=high-audit+diff-signoff carbon=scout+dual-audit
- playbook: updated(playbook/PATTERNS.md,playbook/ANTI-PATTERNS.md)

## Headline Summary (Honest Scope)

Wave-NC1 brings up **`NemoChonk-Nano-95B-A7B-Preview` `UD-Q4_K_XL`** end-to-end on one 32 GiB B70 with **host-RAM MXFP4 experts** (`44.6250 GiB` in host RAM, only `5.36 GiB` model VRAM via a `191 MiB` `2 × 30`-expert staging ring), exact `0-ULP` GPU operator gates, exact `mistral_common` v15 chat formatting/tokenization, and Pilot #2 `xetile16_v0.hpp` MXFP4 CPU contract registration — with **zero new GPU faults**, `sycl::malloc_host` fully removed, and unchanged whole-image `.ze_info` spill/private/thread-buffer counts (`new_or_changed=[]`).

- **Throughput is bring-up smoke, not a performance headline.** All three NemoChonk smokes run with `44.62 GiB` MXFP4 experts paged from host RAM off **NTFS-3G USB RAID** via `mmap` and synchronous staging (no hot-expert VRAM cache or async `shortcut_moe_pos1` H2D overlap yet). On the identical binary, prompt and flags, warming OS page cache alone lifted raw decode from **`0.35 tok/s` (`32 tok in 87988.73 ms`)** to **`1.97 tok/s` (`32 tok in 15740.95 ms`)** and cut load time from **`26.88s` to `8.37s`**. Performance optimization is deferred to Wave-NC2.
- **Determinism:** identical raw runs produced `SHA1=SHA2=c5ed0c685de3ededece369368e959a5e70d70ebe9d332498a09b230fa5497a73` (`SMOKE2_DETERMINISTIC_MATCH=PASS`).
- **Cross-lane regression clean:** Muse `UD-Q5_K_XL` smoke passed at **`25.39 tok/s`** decode, `20.76 GiB` VRAM, `0` faults. No model server is left running.

## Model, Shards & Architecture

- **Source:** `unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF` `UD-Q4_K_XL` (2 shards, `952 + 96 = 1,048` trunk tensors: `F32` 598 = `0.1742 GiB`, `Q8_0` 394 = `4.8995 GiB`, `MXFP4` 56 = `44.6250 GiB`); `mtp-Q8_0.gguf` (`3.288 GiB`, `29` tensors, deferred to Wave-NC3).
- **Storage isolation:** stored strictly under `/mnt/raid-models/models/unsloth--NemoChonk-Nano-95B-A7B-Preview-GGUF/`, with **`0 B`** written to `/` for model weights.
- **Architecture:** `nemochonk` MoE `512×10`, `L=40`, `E=3072`, `FF=12288`, `H=16/1`, `HD=256`, `V=262144` (HC-3, GDP + MQA/DSA, host-RAM MXFP4 experts).

| File | Exact bytes | Size | Format | Tensors | KV metadata |
|---|---:|---:|---|---:|---:|
| Shard 1/2 | `49,524,185,280 B` | `46.123 GiB` | `GGUF v3` | `952` | `67` |
| Shard 2/2 | `3,858,659,584 B` | `3.594 GiB` | `GGUF v3` | `96` | `3` |
| `mtp-Q8_0.gguf` | `3,530,492,736 B` | `3.288 GiB` | `GGUF v3` | `29` | `65` |

## Binary, `.ze_info` & Kernel Gates

- **Installed binary SHA-256:** `09a372880ca72f0db3be82886c1d67706d7e6b120b88b77944202b5b82650ae2` — dual-installed at `arcane/build/b70_engine` and `~/.local/bin/b70_engine` (both hash identically), plus `arcane_tokenizer` (`367K`). Intermediate Wave-NC1 build `280859d0db1bb318548ad91a735875700d5e506dd63158033178e63e596a38d1`.
- **Baseline (Wave-LFM2) SHA-256:** `ca5e298590b44921df31c802e423d29ad82d40acbb6c808faf90ff82e2215034`.
- **Final Astra 6.3 sign-off:** **`VERDICT: PASS` (`P0=0 P1=0 P2=0`)**.
- **Forbidden builtin audit:** subgroup shuffle/broadcast builtins in `nemochonk_*.hpp` = **`0`**; `sycl::malloc_host` = **`0`**.

| `.ze_info --baseline` metric (whole binary vs Wave-LFM2) | After | Delta |
|---|---:|---:|
| `images` | 67 | `+2` |
| `kernels` | 6240 | `+29` |
| `spills` (kernels with spill) | 19 | `+0` |
| `private_kernels` | 17 | `+0` |
| `thread_buffer_kernels` | 42 | `+0` |

- **`new_or_changed=[]`** — no pre-existing kernel codegen changed. `nemochonk_tu.cpp` is its own TU, avoiding cross-TU `RetryManager` effects.
- **Decoupled GPU test `.ze_info`:** `images=2`, `kernels=22`, `spills=0`, `private_kernels=0`, `thread_buffer_kernels=0`.
- **Env gates:** `arcane_kernel_gate.py env-check --strict-allowlist` → `ok: true`, `violations: []`, `stale_allowlist: []`; `arcane_kernel_gate.py env-check --no-allowlist arcane/include/kernels/registry/xetile16_v0.hpp` → `ok: true`, `direct_getenv: 0`.

## Unit / CI Tests & Audits

| Gate | Result | Detail |
|---|---|---|
| `test_nemochonk_ops_cpu` | `NEMOCHONK_OPS_CPU_PASS checks=726434 failures=0` | Built with `-O2 -fsanitize=address,undefined` |
| `test_nemochonk_ops_gpu` | `NEMOCHONK_OPS_GPU_PASS checks=456 failures=0` | Card 0, **`0-ULP`** parity |
| `test_nemochonk_tokenizer_cpu` | `checks=336 fails=0` | `-O2 -fsanitize=address,undefined`; differential vs `llama.cpp`: `403,615` span checks + `15,017` real 262k-vocab token-ID checks = **`0` mismatches**; verbatim Jinja2 diff vs real GGUF `tokenizer.chat_template`: **`868`** cases = **`0` mismatches, `0` exceptions**; 9,999/10,000/10,001-digit O(n) grouping |
| `test_xetile16_v0_registry_cpu` | `checks=655 fails=0` | `-O2 -fsanitize=address,undefined`; `kGgmlMxfp4=39`, `26` golden hashes (`24` Pilot #1 + `2` MXFP4 vectors); `@status: experimental` pending Wave-NC2 GPU G2 graduation |
| `test_pack_abi_cpu` | `PACK_ABI_CPU_PASS bytes=264 checks=138` | ABI layout & size checks |
| `test_windows_portability_cpu.py` | `17/17 OK` | Windows portability |
| `test_build_aot_target.py` | `5/5 OK` | AOT target mapping |
| `test_make_release_packs_613.py` | `5/5 OK` | Added `libarcane_nemochonk.so`, `"9"`, `"nemochonk"` in `scripts/make-b70-runtime-release.sh` |

### Key Audit Fixes Landed

- **Track A (Opus 5.6 + Astra 6.3 + Carbon Pro):** removed `sycl::malloc_host` → **4096-B aligned pageable RAII host buffers** (`h_stage`, `h_ids`, `h_jobs`); added SLM `bad` non-finite rejection in `RouteKernel`/`ref::route` (`ids=-1, wts=0`); added exact SIMT `grf_size<128>` `IndexerProjKernel` (`reduce_over_group(plus)`) for F32 `indexer.proj`; removed strict-aliasing casts (`std::memcpy`); `reset()` sets `broken=true` before `q.memset` and clears it after `q.wait_and_throw()`; validated `max_ctx` `1..2097152` & `vocab_size > 0`; `size_t` ceiling division; updated `scripts/make-b70-runtime-release.sh`.
- **Track B (Kimi K3.2 Flash + Carbon Pro + Astra 6.3):** `nemochonk_chat_parts` updated to verbatim `mistral_common` v15 (`<s>`=1, unconditional `[SYSTEM_PROMPT]`=17/18 and `[TOOL_RESULTS]`=7/8 even on empty content, `[MODEL_SETTINGS]`=36/37 defaulting `""`→`"high"` while explicit `"off"`/`"none"`/`format_chat(false)` omit settings, `[INST]`=3/4, `</s>`=2, literal special-token text, consecutive same-role merge with `\n\n`, trailing-space strip on assistant runs); `b70_engine.cpp` `chat_effort` nemochonk branch; removed `"pixtral"` from `is_tekken_pre()`; added `"nemochonk"` to `native_text_chat_family()`; removed dead `"tekken-num3"` from `pre_max_digits()`; O(n) digit-run grouping.

## Live Card-0 Verification (`--kv f16 --mode lossless`, `TOTAL_NEW_GPU_FAULTS=0`)

### Smoke 1 — Chat Lossless (`--ctx 4096 --gen 32`, Final Binary `09a37288...`, Default `[MODEL_SETTINGS] high`)

- **`SMOKE1_EXIT=0`**, load **`9.54s`**, model VRAM **`5.36 GiB`** (expert staging `2 × 30` experts = **`191 MiB`**, **`44.62 GiB`** MXFP4 experts held in host RAM).
- Prefill **`28 tok in 103487.85 ms (0.3 tok/s)`**, decode **`32 tok in 75034.14 ms (0.41 tok/s)`** (`TOKENS[0]=34` `[THINK]`).
- Text:
  > `I need respond to user simple question capital France one short sentence. I'll respond "The capital of France is Paris." Ensure one short sentence. No need`
- Final binary Smoke 2 raw `"The capital of France is"`: **`SMOKE2_EXIT=0`**, load **`17.42s`**, **`RAW_SHA=c5ed0c685de3ededece369368e959a5e70d70ebe9d332498a09b230fa5497a73`** (**`EXACT_SHA_MATCH=PASS`**), **`TOTAL_NEW_GPU_FAULTS=0`** (since `2026-12-28 05:41:45`).
- Earlier intermediate build `280859d0...` Smoke 1 (pre-default `[MODEL_SETTINGS]`): load `31.97s`, prefill `16 tok in 149936.44 ms (0.1 tok/s)`, decode `32 tok in 89610.62 ms (0.35 tok/s)`, `TOKENS[0]=34`, `"I need respond to user: What is capital of France? Answer in one short sentence. I'll respond \"The capital of France is Paris.\" One short"`.

### Smoke 2A / 2B — Raw Prompt Cold vs Warm OS Page Cache (`--prompt "The capital of France is"`, `--ctx 4096 --gen 32`)

| Metric | Smoke 2A (cold/warming NTFS-3G mmap) | Smoke 2B (OS page cache warm, `B70_PROF=1`) |
|---|---|---|
| Exit | `SMOKE2A_EXIT=0` | `SMOKE2B_EXIT=0` |
| Load time | `26.88s` | `8.37s` |
| Prefill | `6 tok in 18794.11 ms (0.3 tok/s)` | `6 tok in 16748.17 ms (0.4 tok/s)` |
| Decode | `32 tok in 87988.73 ms (0.35 tok/s)` | `32 tok in 15740.95 ms (1.97 tok/s)` |

- Smoke 2B text:
  > ` Paris. It is the largest city in France and one of the most visited cities in the world. Paris is known for its iconic landmarks such as the Eiffel Tower`
- **Deterministic repeat:** `SHA1=SHA2=c5ed0c685de3ededece369368e959a5e70d70ebe9d332498a09b230fa5497a73` (`SMOKE2_DETERMINISTIC_MATCH=PASS`).

### Smoke 3 — Muse Regression (`Muse UD-Q5_K_XL`, `--ctx 4096 --gen 16`)

- **`SMOKE3_EXIT=0`**, load **`6.10s`**, VRAM **`20.76 GiB`**.
- Prefill **`6 tok in 115.14 ms (52.1 tok/s)`**, decode **`16 tok in 590.74 ms (25.39 tok/s)`**.
- Text: ` Paris. The capital of France is Paris. The capital of France is Paris.`

### Fault & Host Headroom Postflight

- **`TOTAL_NEW_GPU_FAULTS=0`** since `2026-12-28 05:10:52`.
- `/` free **`58 GiB`**, `/mnt/raid-models` free **`3.2 TiB`**, host RAM available **`109 / 117 GiB`**.

## Compiler Note, Deferred Work & Playbook Curation

- **`reduce_over_group` summation-order note:** SYCL does not guarantee summation order for `reduce_over_group`; the current CPU reference matches `icpx 2026.3`, so **rerun `test_nemochonk_ops_gpu` after compiler upgrades**.
- **Deferred to Wave-NC2:** `B70_PROF=1` instrumentation inside `nemochonk_graph.hpp`; `~22–24 GiB` Card-0 VRAM hot-expert cache; async `shortcut_moe_pos1` H2D overlap & RAM pre-faulting; Pilot #2 `xetile16_v0.hpp` GPU G2 `stable` graduation; Q8_0 `indexer.proj` exact kernel; `universal_server.py` / `tokenizer_pipe.hpp` `nemochonk` `--serve` wiring. **`mtp-Q8_0`** deferred to Wave-NC3.
- **Playbook curation:** merged two concise, non-duplicate transferable entries:
  - `playbook/PATTERNS.md` — *Aligned Pageable Host Staging RAII for Host-RAM MoE Experts (Avoid `sycl::malloc_host`)* (Section 5).
  - `playbook/ANTI-PATTERNS.md` — *Cold Random `mmap` Page Faults on USB/NTFS-3G RAID Mistaken for GPU Decode Speed (and `curl --retry` with `-C -`)* (ROI & Process Traps).
