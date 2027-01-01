# Arcane v2.11 — Wave HP-3 Live Linux B70 Re-Verify (`turind8`)

- **Wave:** `turind8-wave-hp3-live-reverify`
- **Host:** `steve-TURIND8-2L2T`
- **GPU Topology:** `1× Intel Arc Pro B70 32 GiB` (`0000:03:00.0`, `level_zero:0`, `renderD129`, `ZE_AFFINITY_MASK=0`)
- **Server Commit:** `cfa2129a40ec797b03bee61ca28c69d84d0ec8ef` (baseline HP-1 receipt: `0e8eaf80b1c8ff60dc8e11daa857d6d9a9bdfc11`)
- **Release Binary:** `arcane-v2.11-universal` (`bin/arcane` `sha256=621bfc1ca1f6ef404676b62a46d1151b387aaa978dee45d96bb137106b31deba`)
- **Model:** `Qwen4-35B-A3B-XeBit4` (safetensors dir) + `DBlaze-V4` (`--dflash-spec 7 --ctx 8192 --kv q8_0 --mode balanced`)
- **Isolation:** `env -i` + `python3 -I -B universal_server.py --cors-origins https://socialstream.ninja` with `ARCANE_ALLOW_PRIVATE_NETWORK=1`, `B70_HOST_CACHE_MB=1024`, `B70_HOST_CACHE_STATS=1`
- **Verdict:** **6/6 PASS** (`total_process_elapsed_s=16.39`, `load_s=13.21`, `fdinfo_ready_gib=20.691`, `SIGTERM=0.664 s`, `rc=0`, `orphans_after_exit=0`, `journal_fault_delta=0`, `dmesg_fault_delta=null`)

## Before (HP-1 `0e8eaf80b1`) vs After (HP-3 `cfa2129a40`)

| # | Check | Before (HP-1 `0e8eaf80b1`) | After (HP-3 `cfa2129a40`) | Status |
|---|---|---|---|---|
| 1 | Safetensors dir `B70_VRAM_BUDGET_MIB=8192` pre-load refusal | `rc=0`, spawned `bin/arcane`, allocated `20.34 GiB` | `rc=1` in `0.267 s`, `spawned=[]`, `0` GPU alloc (`need ~21.11 GiB > 8.00 GiB`) | **PASS** |
| 2 | `GET /props` | Not implemented | HTTP `200` in `0.52 ms` (`n_ctx=8192`, `total_slots=1`, `model_alias=qwen4-35b-a3b-xebit4`, `build_info=arcane-0.5.0-arcane`) | **PASS** |
| 3 | CORS `OPTIONS` preflight + `ARCANE_ALLOW_PRIVATE_NETWORK=1` | Missing `X-Client-Request-Id`/`X-Request-Id` & PNA env flag | HTTP `204` in `0.34 ms`, allows `X-Client-Request-Id` & `X-Request-Id`, exposes `X-Request-Id`, `Access-Control-Allow-Private-Network: true` | **PASS** |
| 4 | `POST /apply-template` (`add_generation_prompt=false`) | Returned identical `177`-char prompt ending in `<\|im_start\|>assistant\n<think></think>` | `true=177` chars, `false=140` chars ending in `<\|im_end\|>\n` | **PASS** |
| 5 | SSE `100%`-cache-hit `timings` | Omitted `prompt_per_second` & `prompt_per_token_ms` when `prompt_n==0` | `cache_n=29`, `prompt_n=0`, all 9 keys present (`prompt_per_token_ms=0.0`, `prompt_per_second=0.0`, `predicted_per_second=192.1902`) | **PASS** |
| 6 | SSE `logprobs=true` when `logprobs=0` | HTTP `200`, silent `logprobs=null`, no warning | HTTP `200`, `logprobs=null`, `x_arcane_warning` emitted in SSE final chunk (and `X-Arcane-Warning` header on non-stream) | **PASS** |

## Check Details

- **Check 1 (Pre-load Refusal):**
  - `VramBudgetExceededError: Pre-load VRAM budget exceeded for qwen4_moe_text: need ~21.11 GiB/card (weights=20.08 GiB, kv=0.33 GiB for 1x8192 q8, workspace=0.70 GiB) > available 8.00 GiB/card; estimated max fitting slots=0`
  - Estimate (`21.11 GiB`) tracks actual live `fdinfo` ready footprint (`20.691 GiB`) within `+2.0%`.
- **Check 2 (`GET /props`):**
  - Returned `default_generation_settings={n_ctx: 8192, params: {n_predict: -1}}`, `total_slots=1`, `model_path=qwen4-35b-a3b-xebit4`, `model_alias=qwen4-35b-a3b-xebit4`, `modalities={vision: false, audio: false}`, `build_info=arcane-0.5.0-arcane`, `chat_template` (`11,670` chars).
- **Check 3 (CORS Preflight + PNA):**
  - Server started with `ARCANE_ALLOW_PRIVATE_NETWORK=1` and `--cors-origins https://socialstream.ninja` (exact origin required; `*` refused by design).
  - `OPTIONS /v1/chat/completions` returned `204` with `Access-Control-Allow-Origin: https://socialstream.ninja`, `Access-Control-Allow-Headers: X-Client-Request-Id, X-Request-Id, Content-Type, Authorization, X-Arcane-Session, X-Arcane-Priority, X-Arcane-Pair-Token`, `Access-Control-Expose-Headers` starting with `X-Request-Id`, and `Access-Control-Allow-Private-Network: true`.
- **Check 4 (`POST /apply-template`):**
  - `add_generation_prompt=true`: `177` chars (ends with `<|im_start|>assistant\n<think></think>`).
  - `add_generation_prompt=false`: `140` chars (ends with `<|im_end|>\n`; trailing assistant + think tags stripped cleanly).
- **Check 5 (SSE `100%`-Cache-Hit `timings`):**
  - Prime non-stream: `cache_n=0, prompt_n=29, prompt_ms=43.8596, prompt_per_second=661.201, predicted_n=7, predicted_per_second=189.3421`.
  - SSE cache hit: `cache_n=29, prompt_n=0, prompt_ms=15.7734, prompt_per_token_ms=0.0, prompt_per_second=0.0, predicted_n=7, predicted_ms=36.4223, predicted_per_token_ms=5.2032, predicted_per_second=192.1902`.
  - Missing/non-numeric keys: `[]`.
- **Check 6 (SSE `logprobs=true` Warning):**
  - SSE final chunk emitted `choices[0].logprobs: null` and `x_arcane_warning: "logprobs requested but engine does not advertise logprobs=1 (returning logprobs=null)"`.
  - Non-stream control emitted `X-Arcane-Warning: logprobs requested but engine does not advertise logprobs=1 (returning logprobs=null)`.

## System & Teardown Hygiene

- `SIGTERM` to exit: `0.664 s`, `rc=0`, `forced_sigkill=false`
- `orphans_after_exit`: `0`
- `MemAvailable`: `13455.0 MiB` → `13225.1 MiB` (`SwapFree`: `36863.7 MiB` → `36863.7 MiB`)
- `journal_fault_delta`: `0` (cursor `s=635bc8d81d8445e49273859e3626197e;i=7c5503;b=c44ebb9bbd3d443f982d492398606a9f;m=1fce5aa14;t=663fb8e9e1dd7;x=eee03ab75c07b98b`)
- `dmesg_fault_delta`: `null` (`dmesg` restricted for unprivileged user)
- `zero_repo_edits=true`, `zero_compiles=true`
