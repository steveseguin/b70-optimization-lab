# Live B70 Silicon Verification: AI-5090 Wave HP-1 (`2062259dcc`)

- **Wave:** `turind8-wave-hp1-llama-dropin-live-verify`
- **Host / GPU:** `steve-TURIND8-2L2T`, single **`Intel Arc Pro B70 32 GiB`** (`0000:03:00.0`, `level_zero:0`, `renderD129`)
- **Stack:** `universal_server.py` @ `2062259dcc` (`HEAD=16c464a4`, `python3 -I -B`, clean `env -i`) driving shipped `arcane-v2.11-universal` `bin/arcane` (`621bfc1ca1f6...`, zero compiles, zero local lab edits)
- **Run Time:** `34.26 s` (`13.21 s` load, `20.691 GiB` `fdinfo`, `SIGTERM 0.664 s`, `0` orphans, **`0` GPU faults**)

## Check Matrix

| Check | Result | Evidence |
|---|---|---|
| **(1) `GET /slots`** (idle & busy) | **PASS** | Idle (`0.56 ms`, `is_processing=false, phase='idle'`), busy caught (`122` polls, `id_task=0, is_processing=true, phase='processing'`), returned to idle |
| **(2) `POST /tokenize`** (plain + `with_pieces`) | **PASS** | `0.50 / 0.29 ms`, `11` tokens, `ids_match=true`, exact round-trip `'Hello Arcane on Intel Arc Pro B70!'` |
| **(3) `POST /apply-template`** | **FAIL (Bug #2)** | `add_generation_prompt=true` and `false` returned **identical `177`-char prompts** ending in `<\|im_start\|>assistant\n<think></think>` (`line 18974` misses `<think></think>` tail!) |
| **(4a) OpenAI NS default `timings`** | **PASS** | All 9 `llama.cpp` keys present (`prompt_n=29`, `predicted_n=7`, `prompt_per_second=723.84`, `predicted_per_second=189.45`), `logprobs=null` |
| **(4b/4e) `logprobs=true, top_logprobs=2/3`** | **NOTE (Bug #4)** | Returned `HTTP 200` with **`logprobs=null`** silently on both NS & SSE with shipped `v2.11` `bin/arcane` |
| **(4c) Invalid `top_logprobs=3` only** | **PASS** | Clean `HTTP 400`: `'top_logprobs requires logprobs=true'` |
| **(4d) OpenAI SSE default `timings`** | **FAIL (Bug #3)** | Emitted `timings` (`cache_n=29, prompt_n=0, predicted_per_second=192.81`) **but omitted** `prompt_per_second` & `prompt_per_token_ms` when `prompt_n == 0` |
| **(5) Pre-load VRAM budget refusal (`8192 MiB`)** | **FAIL (Bug #1 — CRITICAL)** | **`Qwen4` safetensors dir bypassed check!** `line 8795` (`if not path.is_file(): return None`) failed open, spawned `bin/arcane`, allocated **`20.34 GiB`** VRAM! |

- **GGUF control probe (`Inkling-2-Mini-UD-IQ4_XS.gguf`, `B70_VRAM_BUDGET_MIB=8192`):** `rc=1`, `matched=True` (`VramBudgetExceededError: need ~16.15 GiB/card (weights=14.65, kv=0.80, ws=0.70) > 8.00 GiB/card; max_fitting_slots=0; SWA waste=+0.58 GiB; 0 GPU alloc`)

## Surgical Root Causes Found for AI-5090

1. **CRITICAL — `universal_server.py:8795`:** `estimate_model_vram_budget()` returns `None` if `not path.is_file()`, silently bypassing `B70_VRAM_BUDGET_MIB` / `B70_VRAM_CAP_MIB` for **all safetensors directories** (`Qwen4-35B-A3B-XeBit4`). Fix: sum `*.safetensors` + parse `config.json` when `path.is_dir()`.
2. **`universal_server.py:18974`:** `/apply-template` with `add_generation_prompt=false` only strips `<|im_start|>assistant\n` and does not strip Qwen4's trailing `<think></think>`.
3. **SSE `timings`:** Emit `prompt_per_second=0.0` / `prompt_per_token_ms=0.0` (or keep full 9-key schema) even on `prompt_n == 0` cache hits.
4. **`logprobs=true`:** Decide whether to return `HTTP 400/501` when worker lacks logprobs capability instead of silently returning `HTTP 200` with `logprobs=null`.

## Hygiene

- `total_process_elapsed_s=34.26 s` | `mem_before=13,483.1` / `mem_after=13,228.9 MiB` | `swap_after=36,863.7 MiB`
- `SIGTERM 0.664 s` (`rc=0`, `0` orphans), `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`
- `journalctl -k --after-cursor` (boot baseline): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
