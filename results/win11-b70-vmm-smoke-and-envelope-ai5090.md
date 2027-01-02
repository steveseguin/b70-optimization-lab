# Windows 11 Intel Arc Pro B70 Live Zero-oneAPI Smoke & Gemma-4 26B VMM Envelope Baseline (AI-5090)

- **Host / OS:** AI-5090, Windows 11 Pro (Build 26200)
- **GPU / Driver:** Intel(R) Arc(TM) Pro B70 Graphics (`BMG-G31`, PCI `0000:04:00.0`, `31,906 MiB`), WHQL `32.0.101.9261`
- **Runtime:** Zero-oneAPI portable bundle (`bare PATH`, `oneapi-2026.3+` staged DLLs, `python -I -B`)
- **Codebase:** Wave HP-1 (`2062259dcc`) + Wave HP-2 Win11 VMM Paged KV (`aee619cfd8`) + Wave HP-3 SSN/Drop-in (`cfa2129a40`)
- **Release ZIP:** `arcane-v2.11-universal-bmg_g31-win64-x86_64.zip` (`sha256=9657fcf86f8ef01f1d71fa0083c7f3414751ea37ee2a41b271133c30f19aefbb`, `24/24` SHA-256 verified)

## 1. Live Zero-oneAPI Release Smoke (`gemma-4-E4B-it-Q8_0.gguf`, `ctx=4096`, `kv=q8_0`)

| Check | Result | Detail |
|---|---|---|
| Archive integrity & bare PATH | **PASS** | `24/24` SHA-256 verified, `manifest_verified=true`, `bare_path_engine_rc=0` |
| Load & first-token latency | **PASS** | `load_s=4.67s`, `ttft_ms=37.97 ms` |
| `/health` & `/v1/models` | **PASS** | `status=ready`, `arch=gemma4` |
| `/v1/messages` (Claude Code) | **PASS** | Non-empty response |
| `/v1/responses` (Codex CLI NS + SSE) | **PASS** | Completed + streaming deltas (`ttft_ms=37.97 ms`) |
| `/v1/chat/completions` | **PASS** | Completed |
| Hygiene | **PASS** | `orphans=0`, `temp_pruned=True` |

## 2. Live Gemma-4 26B `UD-Q8_K_XL` (`Q8 KV`) Win11 VMM Paged KV Baseline (BEFORE P0-1 Circular SWA & P0-2 Multi-Slot MTP)

| Config | VMM Paged KV | Load VRAM | 1-Slot tok/s | Burst Agg tok/s | TTFT p50 / p99 / max (s) | Staircase Spread | Cold TTFT (s) | Quality | Drop-in (`/props` `/slots` `/tokenize` `/apply-template`) |
|---|---|---:|---:|---:|---|---:|---:|---:|---|
| `12x1K` | Static (ctx=1024) | 27.15 GiB | 72.37 | **213.37** (12/12) | 0.894 / 1.186 / 1.190 | 3.07x | 0.123 | **12/12** | ALL OK (CORS+X-Client-Request-Id=OK) |
| `10x4K` | Active (VA on-demand) | 26.05 GiB | 71.56 | **192.33** (10/10) | 0.908 / 1.092 / 1.095 | 2.39x | 0.221 | **12/12** | ALL OK (CORS+X-Client-Request-Id=OK) |
| `12x4K` | Active (VA on-demand) | 26.10 GiB | 71.13 | **204.28** (12/12) | 1.021 / 1.317 / 1.321 | 2.93x | 0.218 | **52/52** | ALL OK (CORS+X-Client-Request-Id=OK) |

## 3. Key Findings & Honest Caveats (Baseline Ready for P0-1 / P0-2 / P0-3 Comparison)

- **12x4K load OOM eliminated by Wave HP-2 Win11 VMM Paged KV:** `Gemma-4 26B UD-Q8_K_XL` at `12x4K Q8 KV` previously OOM-crashed at load (>32 GiB static KV). With Win11 Level Zero VMM Paged KV (`reserved=5280 MiB VA, physical=0.00 MiB, page=2 MiB`), it loads cleanly at **`26.10 GiB`**, delivers **`204.28 tok/s`** aggregate burst throughput (`12/12`), **`52/52`** deterministic quality, and **`0.218 s`** cold first-reply TTFT (zero Windows SYCL JIT stall).
- **Why P0-1 circular SWA KV still matters:** Under short/medium concurrent prompts, VMM Paged KV commits only touched pages; under simultaneous 12x4,096 worst-case full-context occupancy, linear SWA allocation still requires `~5.48 GiB` (`+3.63 GiB` over bounded `W=1024`). P0-1 will bound worst-case physical KV to `~1.85 GiB`.
- **Why P0-3 batched prefill still matters:** Axis-3 burst TTFT measured a **`2.93x` staircase spread** (`0.45s -> 1.32s` across 12 simultaneous arrivals), quantitatively tracking serialized `WC` prefill for P0-3 verification.
- **OOM preflight refusal (`Axis 6`):** Verified fail-closed `VramBudgetExceededError` before spawning `b70_engine` on `10x` over-allocation.
