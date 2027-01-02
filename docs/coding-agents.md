# Running Local Coding Agents on Arcane (`v2.11`)

Arcane's zero-dependency server (`arcane/serve/universal_server.py`, Python 3 stdlib only) serves **all three coding-agent wire protocols** out of one process:

> **The v2.11 download has two of the three.** `/v1/responses` (Codex) is in this repository's server and in no release yet: v2.11 answers it with a 404. So are the tool-call fixes for Gemma 4 and MiniCPM-o, turning thinking off for Muse and Inkling, and NemoChonk's tool calls, draft and thinking control. For those, run `arcane/serve/universal_server.py` from a checkout of `main` with the v2.11 `bin/arcane`.

- **Anthropic Messages** (`POST /v1/messages`, streaming & non-streaming) — **Claude Code**
- **OpenAI Responses** (`POST /v1/responses`, streaming & non-streaming SSE + `fc_*`/`call_*` tool calls + `reasoning_tokens`) — **Codex CLI**
- **OpenAI Chat Completions** (`POST /v1/chat/completions`) — **OpenCode**, **Cursor**, **Cline**, **Aider**, and **Arcane Desktop**

All metrics below come from live Intel Arc Pro B70 (`BMG-G31`) verification runs in `results/arcane-v211-*-turind8.{md,json}` (commits `4ed8b483` through `23cf74da`, zero GPU faults).

---

## 1. Copy-Paste 3-Line Client Setup

Assume Arcane is listening on `http://127.0.0.1:8001` (change host/port for remote `1×`–`6×` B70 hosts).

### Claude Code (`/v1/messages`)

```bash
export ANTHROPIC_BASE_URL="http://127.0.0.1:8001"
export ANTHROPIC_AUTH_TOKEN="arcane-local"
claude --model qwen4-35b-a3b
```

### Codex CLI (`/v1/responses`)

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8001/v1"
export OPENAI_API_KEY="arcane-local"
codex -m qwen4-35b-a3b
```

### OpenCode (`/v1/chat/completions`)

```bash
export OPENAI_BASE_URL="http://127.0.0.1:8001/v1"
export OPENAI_API_KEY="arcane-local"
opencode
```

### Cursor (`/v1/chat/completions`)

1. Open **Settings → Models → OpenAI API Key** and set **Override OpenAI Base URL** to `http://127.0.0.1:8001/v1` (or your LAN/tunnel B70 server URL).
2. Enter any non-empty placeholder key (e.g. `arcane-local`) and add your loaded model name from `GET /v1/models`.
3. Enable the custom model and start chatting / tool-calling directly.

---

## 2. Launching the Arcane Server (Linux & Windows 11)

### Linux (`arcane-v2.11-universal` tarball, zero oneAPI required)

```bash
B70_HOST_CACHE_MB=1024 python3 -I -B ./serve/universal_server.py \
  --engine ./bin/arcane --model /path/to/model.gguf \
  --ctx 32768 --kv q8_0 --mode balanced --port 8001
```

### Windows 11 (build the ZIP yourself)

The v2.11 release has a Linux bundle only. A ZIP built from `main` ran on a B70 under Windows 11, with Gemma 4 E4B and 26B ([test](../results/win11-b70-vmm-smoke-and-envelope-ai5090.md)). No release has that ZIP yet. `arcane/scripts/make_windows_release.ps1` packs a Windows build into a portable ZIP (`bin/arcane.exe`, `bin/arcane_tokenizer.exe`, the Intel oneAPI runtime DLLs and the `serve/*.py` modules). Extract that ZIP and launch from any PowerShell window without installing oneAPI:

```powershell
$env:B70_HOST_CACHE_MB = "1024"
python -I -B .\serve\universal_server.py `
  --engine .\bin\arcane.exe --model C:\models\model.gguf `
  --ctx 32768 --kv q8_0 --mode balanced --port 8001
```

> **Note:** Both `python3 -B` and isolated `python3 -I -B` are supported (including `/v1/realtime` WebSocket Omni sessions after commit `5df011971e`). For `Inkling-2-Mini`, also set `INK_SNAP_MAX_MB=1536`.

---

## 3. Silicon-Verified Flagship Hardware & KV-Cache Matrix (`1×`–`6×` Arc Pro B70)

The measurements below used the shipped `arcane-v2.11-universal` engine (`BMG-G31`), some of them with the newer server from `main`, except NemoChonk on `4×`, which used a build from `main`. All had `0` GPU faults:

| Model | Cards / VRAM (`fdinfo`) | Recommended KV & Host Cache | Warm Prefix Speedup (`~21–26K`) | Observed Decode | 3-API Coding / Omni Status | Receipt |
|---|---|---|---|---|---|---|
| **Qwen4 35B-A3B** (`XeBit4` + `DBlaze-V4`) | `1× B70` (`20.21 GiB`) | `--kv q8_0`, `B70_HOST_CACHE_MB=1024` | `3,089 ms → 344.5 ms` (**`8.97×`**, `99.24%` hit) | **`472.5 t/s`** | Claude `3/3`, Codex `6/6`, OpenAI `24/24` AST + tool | `4ed8b483`, `a97ca1aa` |
| **Inkling 2 Mini** (`UD-IQ4_XS` + `DFlash-2`) | `1× B70` (`20.03 GiB`) | `--kv f16`, **`INK_SNAP_MAX_MB=1536`**, `B70_HOST_CACHE_MB=1024` | `24K` snapshot `981–1,000 MiB` (requires `INK_SNAP_MAX_MB>=1536`) | **`210.9 t/s`** | Wave HD verified `10/10` (thinking-off + tool clean) | `97e6c80b`, `bd611e57` |
| **Muse Glimmer 1.5 30B** (`INT4/Q4_K` + `DFlash-2`) | `1× B70` (`16.21 GiB`) | `--kv q8_0`, `B70_HOST_CACHE_MB>=1024` (**`2048`** for 32K multi-turn) | `12,288 ms → 395.4 ms` (**`31.07×`**, `98.99%` hit) | **`200.1 t/s`** | Wave HD verified `10/10` (default `k=15` + thinking-off + ATEM) | `771aaa04`, `bd611e57` |
| **Qwen 3.8 27B** (`Q4_K_M`, dense 64L) | `1× B70` (`19.15 GiB`) | `--kv q8_0`, **`B70_HOST_CACHE_MB>=4096`** (`24K` KV = `3,151.1 MiB`) | Requires `>=4096 MiB` host cache to avoid cold `24K` eviction | `17.4 t/s` | `24/24` AST PASS; forced tool call verified | `987ba6d2` |
| **Gemma 4 26B-A4B** (`UD-Q8_K_XL` `2× TP2`) | `2× B70 TP2` (`15.25 GiB`/card) | `--kv q8_0`, `B70_HOST_CACHE_MB>=1024` (**`2048`** for 32K multi-turn) | `20,704 ms → 708.7 ms` (**`29.21×`**, `98.99%` hit) | **`45.8 t/s`** | Wave HF-1 verified **`10/10`** (`6/6` tool calls, `0` channel leaks) | `5e49dea0`, `23cf74da` |
| **MiniCPM-o 5.5** (`Q4_K_M` + 4-Tower Omni) | `1× B70` (`20.14 GiB` text / `24.16 GiB` 4-tower) | `--kv f16` (`--omni`), `B70_HOST_CACHE_MB>=2048` (`24K+`) | 1080p WS slice cache **`2.68×`** (`207.6 → 77.5 ms`, `9/9` hits) | **`57.7 t/s`** | Wave HF-1 verified **`8/8`** (`6/6` tools + `python3 -I` `/v1/realtime` `HTTP 101`) | `396c53f6`, `173db7d8`, `23cf74da` |
| **Mistral 5 Nano (NemoChonk 95B)** (`UD-Q4_K_XL`) | `1× B70` + about `45 GiB` host RAM. `2×` or `4× B70` needs a build from `main` | `--kv f16`, one chat, `B70_HOST_CACHE_MB=2048` (build from `main`) | `69.8 s → 1.5 s` on `4×`, with thinking off | `106.4 t/s` on `4×` with its draft (`--spec 3`) | Needs the engine and server from `main`. `12/13` checks on `4×`. The other reply hit the 256-token limit and was flagged for showing tag names | [Agent test](../results/nemochonk-ep4-v15-tools-mtp-reverify-steve-b70s.md), [cache](../results/nemochonk-host-prefix-cache-steve-b70s.md), [cards](../results/nemochonk-2x-4x-vram-ep-steve-b70s.md) |
| **DeepSeek-V4.1-Flash-1214** (`UD-IQ2_XXS` + `DSpark k=5`) | `6× B70 EP6` (`167.25 GiB` total, `~27.8 GiB`/card) | `--kv fp4`, `B70_HOST_CACHE_MB=1024`, `--ctx 65536` | `6,085 ms → 153.1 ms` (**`39.74×`**, `99.17%` hit) | **`155.2 t/s`** (`5.40` tok/step) | **Crown-Jewel `13/13` PASS** (Claude `5/5`, Codex `5/5`, OpenAI `3/3`) | `a5c5f936` |

---

## 4. Quick Health & Smoke Checks

```bash
# 1) Inspect loaded model, capabilities, and host-cache budget
curl -s http://127.0.0.1:8001/health | python3 -m json.tool

# 2) Verify OpenAI Responses API (/v1/responses)
curl -s http://127.0.0.1:8001/v1/responses \
  -H "Content-Type: application/json" \
  -d '{"model":"local","reasoning":{"effort":"none"},"input":"Reply with OK."}'

# 3) Verify Anthropic Messages API (/v1/messages)
curl -s http://127.0.0.1:8001/v1/messages \
  -H "Content-Type: application/json" -H "anthropic-version: 2023-06-01" \
  -d '{"model":"local","max_tokens":32,"thinking":{"type":"disabled"},"messages":[{"role":"user","content":"Reply with OK."}]}'
```
