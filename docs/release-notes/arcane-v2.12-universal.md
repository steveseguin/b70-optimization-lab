# Arcane v2.12-universal Release Notes

**Release commit:** `d502c7272d6becd2882fe5ecfbc081457f0dcccb`  
**Version string:** `Arcane v2.12-universal`  
**Primary targets:** Intel Arc Pro B70 (`bmg_g31`) on Ubuntu 24.04 x86_64 and Windows 11 x86_64 (`bmg_g31`, `xelpg`)

## 1. Release highlights and diagnostics

- **Zero-oneAPI Linux packaging and Win11 bare-PATH parity.** The Linux `bmg_g31` binary carries `RUNPATH = [$ORIGIN/../lib]`: with `env -i` and no `LD_LIBRARY_PATH`, `bin/arcane --version` prints `Arcane v2.12-universal`, and `ldd` resolves `libsycl.so.9` from `bin/../lib/libsycl.so.9` with zero `not found` entries and zero oneAPI entries. On Windows 11, the portable staged-DLL bundle runs under a bare `PATH` with bundled runtime DLLs and no oneAPI entries on the search path; `arcane.exe --version` and `b70_engine.exe --version` support was verified on the P0-3 wave build (final v2.12-stamped Win11 ZIP verification is pending — see Section 2).
- **Qwen3.8-27B 24K warm-cache diagnostic (compressed KV).** On one B70 (Linux, `kv=q8_0`, 4,096 MiB host cache), T2 prompt reuse rose from 0 cached tokens (0.0%, TTFT 77.88808 s) in v2.11 to 23,675 cached tokens (99.48%, TTFT 1.3737 s) in v2.12 — a recorded T1/T2 TTFT ratio of 56.57 (vs 0.99 in v2.11). T3 reached 99.12% reuse (1.7967 s TTFT, T1/T3 ratio 43.25). This is a warm-cache diagnostic, not a cold-throughput result.
- **Gemma-4-26B long-context capacity breakthrough (P0-1 circular SWA ring + P0-2 WCB).** P0-1 bounds 25 SWA layers (`W=1024`) to 1,280 ring rows per slot instead of 4,096 linear rows, saving 3.42 GiB (3,670,999,040 B) of static SWA KV allocation across 12 slots. On Windows 11, Level Zero VMM first allowed the 12×4K server to load. The P0-1 build then passed 12/12 simultaneous recall checks with the ring enabled. P0-2 later batched short prompt tails. Linux tested both changes together with compressed Q8_0 KV.
- **Linux 10×4K / 12×4K VMM wall cleared.** In v2.11 on one 32 GiB B70, both 10×4K and 12×4K servers loaded but every request failed with HTTP 502 (`VMM device VRAM reserve exceeded`) at 29.651 GiB (0/10 and 0/12 pass). In v2.12 (P0-1 + P0-2 on by default, `B70_HOST_CACHE_MB=1024`), 10×4K passed **10/10** (35.002 s wall, 50.88 output tok/s) and 12×4K passed **12/12** (40.817 s wall, 51.6 output tok/s), with peak measured VRAM of 27.766 and 28.090 GiB and virtual VMM reservations cut from 4,400→400 MiB and 5,280→480 MiB.
- **P0-3 Gemma MTP on circular SWA ring and multi-slot draft support.** Gemma-4-26B MTP (`k=4` / `--spec 4`) runs on the circular SWA ring and preserves wrapped-window recall. Single-card `--draft`/`--vision` + `--slots > 1` launcher gates were lifted for eligible configurations (multi-card `TP > 1` and non-eligible architecture refusals preserved). On Win11 P0-3 verification, 1×4K MTP decode reached 102.15 tok/s and `12×4K --draft` short-burst aggregate reached 293.32 tok/s (`52/52` quality).
- **Qwen4, Inkling-2-Mini and Muse-Glimmer-1.5 streaming and recall.** All Qwen4 turns (3/3) and all Inkling/Muse streams (6/6) returned HTTP 200 with clean `stop` / `[DONE]` completion and recalled the defect on T3. Warm turns reused 98.91–99.48% (Qwen4 with DBlaze-V4), 98.92–99.3% (Inkling-2-Mini with DFlash-2, FP16 KV) and 98.99–99.33% (Muse-Glimmer-1.5 with DFlash, Q8_0 KV) of prompt tokens.
- **Day-1 PewDiePie Ajax-9B & native GGUF `--lora <path>[:scale]` (`f54261f1da`).** Runtime low-rank LoRA (`y += eff_scale * (x @ A^T) @ B^T`) is wired across all 12 `qwen35` projections, with the `q35_match_dims` trailing-singleton-dims fix for `pewdsiepie/Ajax-9B-GGUF` (all 442 tensors padded with `[..., 1, 1]`). Repeatable `--lora` works in the CLI and `universal_server.py` (Studio mode rejects `--lora` before startup). Codex Astra `xhigh` v3 audit: `PASS-with-notes (0 P0, 0 P1, 1 P2)`; standalone GPU oracle passed `36,445,395` checks with `0` spills. Live Card-0 B70 verification (`steve-b70s`, greedy 64 tokens, `dmesg 0 → 0`): `base` `84.08 tok/s`, `--lora ...:0.0` `84.46 tok/s` bit-exact `64/64` tokens, `--lora ...:1.0` `61.17 tok/s` with diff confirmed (`eff_scale=2.0`), and `256×256` vision+LoRA smoke passed on `universal_server.py` (`/health` 200, correct red-square-on-blue answer).
- **Encrypted P2P Remote Inference Bridge (`c71cb55c6e`..`79ac3ffc2d`).** Live 1× B70 `ninja-p2p` E2E proof on `Muse-Glimmer-1.5` (two loopback peers; `12/12` HTTP `200` across the 12 Phase 1B requests and `12/12` in Phase 1A; `1.066 s` peer discovery in Phase 1B). `--zero-archive` is default ON (`0` archived JSON files at the Phase 1B final scan, `8/8` absence checks passed; transient pre-purge writes are not excluded), state directories default to ephemeral `0700` dirs under `/dev/shm` (verified `0700` ephemeral/state modes; room name still appears in ninja-p2p metadata), and adaptive inbox-aware polling (0.01 s active / 0.05 s idle inbox checks before `ninja-p2p read` subprocesses) cut P2P-over-direct wall overhead vs Phase 1A by `-51.0%` (chat sentinel, +137.0→+67.1 ms), `-25.3%` (tok64, +79.5→+59.4 ms), `-44.8%` (SSE, +346.5→+191.3 ms, proxy-buffered SSE) and `-54.1%` (`/v1/responses`, +351.1→+161.1 ms), while `/v1/models` (+6.7%) and `/v1/messages` (+9.2%) rose. `GET /v1/p2p/peers` returned HTTP 200 (`peer_count=1`) at discovery. This is a transport smoke test: all ten generation requests per phase recorded `response_contains_expected=false`, so HTTP 200 and matching token counts do not establish answer correctness or token parity.

## 2. Verified Release Artifacts & Checksums

The initial Linux `bmg_g31` row below is from base release commit `d502c7272d6becd2882fe5ecfbc081457f0dcccb` — the commit used for the Section 3A live receipts (tarball SHA-256 `9ae5d718db43b1794b8182b1e1537cabf2fc93870f3a6dfb84d8505cd9499795`, `bin/arcane` SHA-256 `2b5f617c154cc520025471d692ed1dbd584de324c8814cae9b8d2f770879f63b`). Two refreshed Linux tarballs from `f54261f1da` follow it (their inner `bin/arcane` SHA-256 was not supplied in the refresh notice). The Win11 rows and AI-5090 release checklist remain pinned to base release commit `d502c7272d6becd2882fe5ecfbc081457f0dcccb`.

| Platform / Target | Artifact | Artifact SHA-256 | `bin/arcane` SHA-256 | Status |
| --- | --- | --- | --- | --- |
| Linux `bmg_g31` (Ubuntu 24.04, x86_64) | `arcane-v2.12-universal-bmg_g31-ubuntu2404-x86_64.tar.gz` (`d502c7272d`) | `9ae5d718db43b1794b8182b1e1537cabf2fc93870f3a6dfb84d8505cd9499795` | `2b5f617c154cc520025471d692ed1dbd584de324c8814cae9b8d2f770879f63b` | Verified in Section 3A live Linux receipts (`d502c7272d` build) |
| Linux `bmg_g31` (Ubuntu 24.04, x86_64) | `arcane-v2.12-universal-bmg_g31-ubuntu2404-x86_64.tar.gz` (`f54261f1da`) | `dfa988f67e0c7b859073f31ff27dc21758d4fc945477b361dce0ffd4396feae9` | `n/a` — not supplied in refresh notice | Refreshed `f54261f1da` Linux tarball |
| Linux `bmg_g21` (Ubuntu 24.04, x86_64) | `arcane-v2.12-universal-bmg_g21-ubuntu2404-x86_64.tar.gz` (`f54261f1da`) | `b1cf58650723da3a20c157b2c2f0ec430d64c9378fe55d018edb95ebe1a01935` | `n/a` — not supplied in refresh notice | Refreshed `f54261f1da` Linux tarball |
| Win11 `bmg_g31` ZIP | `arcane-v2.12-universal-bmg_g31-win64-x86_64.zip` | `[PENDING_WIN11_BUILD]` | `[PENDING_WIN11_BUILD]` (or `n/a` per packaging manifest) | Pending final build |
| Win11 `xelpg` ZIP | `arcane-v2.12-universal-xelpg-win64-x86_64.zip` | `[PENDING_WIN11_BUILD]` | `[PENDING_WIN11_BUILD]` (or `n/a` per packaging manifest) | Pending final build |

> **AI-5090 release checklist (required before publishing):**
> 1. Build both final Windows portable ZIPs (`bmg_g31` and `xelpg`) from release commit `d502c7272d6becd2882fe5ecfbc081457f0dcccb` — do not reuse the intermediate Wave HP-7/HP-8 ZIP checksums from the receipts.
> 2. On AI-5090, verify each archive with `-VerifyBarePath` (or manifest SHA-256 check) and run bare-`PATH` `arcane.exe --version` with no oneAPI environment: confirm `rc=0` and stdout `Arcane v2.12-universal`.
> 3. Compute SHA-256 for each final ZIP (and its inner engine executable if publishing that column), then replace **all four** `[PENDING_WIN11_BUILD]` cells above (at minimum the two ZIP SHA-256 placeholders; normalize the binary-hash cells to the published schema).
> 4. Re-run or spot-check the Win11 smoke/drop-in endpoints on the final v2.12 ZIPs and confirm the Section 3 Win11 numbers still apply before removing this checklist note.

## 3. Verified Live Benchmarks

The tables preserve the linked receipts’ measurements. The Windows headroom calculation uses the reported 31.16 GiB dedicated capacity. Unless noted otherwise, quality/capacity checks measure HTTP completion, request availability, or the specific recall/quality gates stated — they are **not** paired exact-token parity proofs, and most multi-slot runs use compressed `Q8_0` KV.

### 3A. Linux 1× B70 — Host `steve-TURIND8-2L2T`

Hardware: 1× Intel Arc Pro B70 32 GiB (`0000:03:00.0`, card 0, `ZE_AFFINITY_MASK=0`). All server parents started under `env -i` without `LD_LIBRARY_PATH`. MiniCPM-o used `python3 -B universal_server.py` so the realtime bridge could import sibling modules. The other runs used `python3 -I -B`.

#### Qwen3.8-27B · 24K prefix reuse (`Q4_K_M`, `kv=q8_0`, `mode=balanced`, `B70_HOST_CACHE_MB=4096`, 1 slot, ctx=32768)

| Metric | v2.11 (`61240e5b5c`) | v2.12 (`d502c7272d`) |
| --- | --- | --- |
| Load (s) | 9.53 | 10.29 |
| Ready VRAM (GiB) | 19.153 | 19.153 |
| T1 prompt / completion tokens | 23661 / 41 | 23679 / 41 |
| T1 cached tokens (%) | 0 (0.0) | 0 (0.0) |
| T1 TTFT (s) / wall (s) | 76.91051 / 79.28305 | 77.7091 / 80.0302 |
| T1 decode (tok/s) | 17.27 | 17.67 |
| T2 prompt / completion tokens | 23812 / 170 | 23799 / 164 |
| T2 cached tokens (%) | 0 (0.0) | 23675 (99.48) |
| T2 TTFT (s) / wall (s) | 77.88808 / 87.53076 | 1.3737 / 10.6789 |
| T2 decode (tok/s) | 17.63 | 17.62 |
| T1 TTFT / T2 TTFT (×) | 0.99 | 56.57 |
| T3 prompt / completion tokens | 24091 / 21 | 24006 / 72 |
| T3 cached tokens (%) | 0 (0.0) | 23795 (99.12) |
| T3 TTFT (s) / wall (s) | 81.10738 / 81.1643 | 1.7967 / 5.8913 |
| T3 decode (tok/s) | — | 17.58 |
| T1 TTFT / T3 TTFT (×) | 0.95 | 43.25 |
| SIGTERM to exit (s) | 0.464 | 0.814 |

Additional v2.12 API checks: Anthropic Messages returned HTTP 200 `end_turn` in 1.918 s; OpenAI Responses returned HTTP 200 `completed` in 1.543 s with all 26 input tokens reused; both generated 37 tokens. The v2.11 T2 AST baseline passed 24/24 vectors, but T3 failed with empty tool arguments. The v2.12 run declared no tools and used a text follow-up for T3. Tool calling and exact output parity remain unverified. Kernel journal fault delta: 0; SIGTERM exit code 0, no orphans.

#### Gemma-4-26B A4B · 10×4K / 12×4K VMM capacity (`UD-Q8_K_XL`, `kv=q8_0`, `mode=balanced`, `B70_HOST_CACHE_MB=1024`)

PT/CT are API prompt/completion tokens. Output rates are total completions divided by wave wall time.

| Wave | Pass | Errors | PT | CT | Wall (s) | Output tok/s | TTFT min (ms) | Median (ms) | Max (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12×1K cold v2.11 | 12/12 | 0 | 9826 | 1536 | 13.417 | 114.49 | 4954.51 | 5742.28 | 6208.2 |
| 12×1K cold v2.12 | 12/12 | 0 | 9826 | 1536 | 13.576 | 113.14 | 4715.37 | 6166.15 | 6326.55 |
| 12×1K steady v2.11 | 12/12 | 0 | 9826 | 1536 | 13.29 | 115.58 | 4825.98 | 5613.18 | 6082.62 |
| 12×1K steady v2.12 | 12/12 | 0 | 9826 | 1536 | 13.479 | 113.96 | 4620.73 | 6094.02 | 6204.59 |
| 10×4K cold v2.11 | 0/10 | 10 | 0 | 0 | 17.497 | 0.0 | — | — | — |
| 10×4K cold v2.12 | 10/10 | 0 | 35028 | 1781 | 35.002 | 50.88 | 20810.87 | 23247.27 | 23768.85 |
| 12×4K cold v2.11 | 0/12 | 12 | 0 | 0 | 14.174 | 0.0 | — | — | — |
| 12×4K cold v2.12 | 12/12 | 0 | 42092 | 2106 | 40.817 | 51.6 | 23904.78 | 27675.17 | 29080.77 |
| 12×4K short v2.12 (no v2.11 arm) | 12/12 | 0 | 1146 | 134 | 0.991 | 135.19 | 545.78 | 754.06 | 755.52 |

| Slots × ctx | Load (s) v2.11 → v2.12 | Ready VRAM (GiB) v2.11 → v2.12 | Peak VRAM (GiB) v2.11 → v2.12 |
| --- | --- | --- | --- |
| 10×4K | 22.44 → 21.65 | 26.162 → 27.238 | 29.651 → 27.766 |
| 12×4K | 22.44 → 22.04 | 26.212 → 27.484 | 29.651 → 28.090 |

All 4K v2.12 logs confirm 1,280 ring rows per slot. Every v2.12 request reported zero cached tokens. All three v2.12 servers exited with code 0 on SIGTERM without forced kills or orphans; `journal_fault_delta=0`. Baseline prose stated 42,082 prompt tokens for 12×4K in error; server logs and usage sums confirm **42,092**.

#### Gemma-4-26B P0-3 MTP (`UD-Q8_K_XL` + `Q4_0-MTP` 307 MB, `--spec 4`, `kv=q8_0`, balanced; 1,024-token SW window, 1,280 ring rows/slot)

29/29 Gemma requests returned HTTP 200 with zero cached tokens.

| Arm and workload | OK | Prompt tokens | Output tokens | Wall (s) | Median TTFT (ms) | Output tok/s |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 × 4K · serial decode | 3/3 | 115 | 384 | 3.3603 | 86.69 | 114.27 |
| 1 × 4K · wrapped recall | 1/1 | 3,162 | 31 | 2.0218 | 1,830.18 | 15.33 |
| 12 × 4K · WCB short burst | 12/12 | 1,242 | 136 | 1.1739 | 949.41 | 115.86 |
| 12 × 4K · serial slot 0 | 1/1 | 34 | 128 | 1.3014 | 100.11 | 98.35 |
| 12 × 4K · FULL-4K | 12/12 | 41,024 | 1,536 | 34.2890 | 25,035.67 | 44.80 |

- Single-slot decode sustained 104.42 (prose), 137.80 (code) and 157.92 (math) tok/s (mean 133.38 tok/s). The 3,162-token wrapped-recall prompt crossed three 1,024-token windows and returned both `AMBER-FALCON-7421` and `COBALT-OTTER-9183`, accepting 24/28 draft tokens.
- The 12-slot short burst had per-request first tokens of 728.36–950.63 ms. The serial slot-0 request sustained 105.73 tok/s decode and accepted 84/172 draft tokens (MTP acceptance is established only for that serial request on the 12-slot server). FULL-4K actual prompts ranged from 3,371 to 3,509 tokens with 128 output tokens each. Load/peak VRAM: 1×4K 21.65 s / 26.523 GiB peak; 12×4K 22.04 s / 28.380 GiB peak.

#### Qwen4-35B-A3B-XeBit4 decode + prefix reuse (DBlaze-V4 `--dflash-spec 7`, 1 slot, ctx=8192, `B70_HOST_CACHE_MB=1024`)

3/3 turns finished with `stop`; emitted engine token counts matched HTTP completion counts.

| Turn | Prompt / output | Restored tokens | First token (ms) | Wall (s) | Client decode tok/s | Accepted / drafted |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| T1 cold | 5,205 / 41 | 0 | 767.9 | 0.9591 | 209.29 | 28 / 80 |
| T2 warm | 5,304 / 36 | 5,246 (98.91%) | 115.8 | 0.2012 | 410.14 | 30 / 42 |
| T3 warm | 5,368 / 34 | 5,340 (99.48%) | 104.5 | 0.1972 | 356.24 | 28 / 42 |

T2 and T3 evaluated only 58 and 28 new prompt tokens. Recorded cold-to-warm first-token ratios were 6.631× and 7.348× across different turns. T3 recalled T1's defect code and function name; load was 14.02 s and VRAM during turns 20.823 GiB. Inputs contain no paired token oracle for exact decode parity.

#### Inkling-2-Mini and Muse-Glimmer-1.5 three-turn prefix reuse (ctx=32768, temp=0, thinking off, 256-token cap)

Inkling-2-Mini UD-IQ4_XS + Q8_0 DFlash-2 draft (FP16 KV, depth 7, 1,536 MiB host cache and snapshots). Muse-Glimmer-1.5 30B INT4 Q4_K + Q4_K DFlash draft (compressed Q8_0 KV, 4,096 MiB host cache, native depth 15). All six streams returned HTTP 200, finished with `stop` and reached `[DONE]`; T1 and T3 recall checks found the expected defect identifiers.

| Turn | Prompt | Cached | Reuse | Output | TTFT (s) | Wall (s) | VRAM (GiB) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Inkling T1 | 8986 | 0 | 0.0% | 201 | 7.6576 | 7.8000 | 20.448 |
| Inkling T2 | 9084 | 8986 | 98.92% | 111 | 0.7239 | 0.8940 | 20.448 |
| Inkling T3 | 9148 | 9084 | 99.3% | 210 | 1.4976 | 1.6703 | 20.463 |
| Muse T1 | 8984 | 0 | 0.0% | 132 | 4.9896 | 5.0629 | 16.332 |
| Muse T2 | 9076 | 8984 | 98.99% | 101 | 0.5427 | 0.6162 | 16.332 |
| Muse T3 | 9137 | 9076 | 99.33% | 77 | 0.4605 | 0.5657 | 16.332 |

Recorded T1-to-follow-up TTFT ratios: 10.58× / 5.11× for Inkling T2/T3; 9.19× / 10.84× for Muse T2/T3. Load times: Inkling 56.05 s (ready VRAM 20.031 GiB), Muse 7.54 s (ready VRAM 16.21 GiB). Both servers exited cleanly on SIGTERM with zero orphans and `journal_fault_delta=0`.

#### MiniCPM-o 5.5 · 1080p vision and `/v1/realtime`

[Four-tower smoke receipt](../../results/arcane-v212-minicpmo-1xb70-turind8.md) · Q4_K_M, FP16 KV, balanced mode, one 8,192-token slot, 1,024 MiB host cache. Vision, audio, TTS and token2wav loaded in **32.013 s**.

| Check | Live result |
| --- | --- |
| Fresh 1920×1080 image on `/v1/chat/completions` | HTTP 200, 578 rows in 9 chunks (66-row overview + 8 × 64-row detail slices), 137.0 ms vision encode, zero cached tokens |
| Vision response | 650 prompt / 42 completion tokens, 0.3764 s TTFT, 0.7036 s wall, `timings.predicted_per_second=130.5161` |
| Quadrant accuracy | 4/4 correct. Red and blue across the top, green and yellow across the bottom. |
| Separate text turn on `/v1/realtime` | HTTP 101, 9 events, first event `session.created` at 22.89 ms, 131.216 ms total |
| WebSocket response | `Hello, it's nice to meet you.` followed by `arcane.video_prompt` and `response.done` (`completed`), `clean_ws_close=true` |

Ready VRAM was 24735.68 MiB (24.156 GiB, matching v2.11) and peaked at 24995.688 MiB in the samples. Engine VmRSS was 193.8 MiB at ready, 598.4 MiB after the checks and 612.0 MiB at the sampled peak. SIGTERM took 0.615 s to exit with code 0 and zero orphans. Total process time was 33.476 s. This run did not exercise audio, speech synthesis or repeated video frames.

### 3B. Windows 11 1× B70 — Host `AI-5090`

Hardware/runtime: Intel Arc Pro B70 (`BMG-G31`, PCI `0000:04:00.0`, `31,906 MiB` = 31.16 GiB dedicated; receipts also cite nominal `31.9 GiB` VRAM), Windows 11 Pro Build 26200, WHQL driver `32.0.101.9261`, zero-oneAPI portable bundle (`oneapi-2026.3+` staged DLLs, bare `PATH` without oneAPI, `python -I -B`).

> **Wave-build provenance:** Win11 P0-1/P0-2/P0-3 figures below come from live verification on the wave commits `a9aea74cae` (P0-1), `f475f1d91f` (P0-2), and `07c2f76d39` (P0-3), plus the HP-1/HP-2/HP-3 baseline — all of which ship in the v2.12 engine lineage. Final v2.12-stamped ZIP re-verification is tracked in Section 2.

#### Zero-oneAPI smoke (`gemma-4-E4B-it-Q8_0.gguf`, ctx=4096, `kv=q8_0`, Wave HP-1+HP-2+HP-3)

- 24/24 archive SHA-256 checks verified; `manifest_verified=true`, `bare_path_engine_rc=0`.
- Load 4.67 s; TTFT 37.97 ms; `/health` (`status=ready`, `arch=gemma4`), `/v1/models`, `/v1/messages`, `/v1/responses` (non-stream + SSE), and `/v1/chat/completions` all passed.
- `orphans=0`, `temp_pruned=True`.

#### Win11 VMM Paged KV envelope baseline before P0-1/P0-2 (`gemma-4-26B-A4B-it-UD-Q8_K_XL`, `Q8` KV)

Previously `12x4K Q8 KV` OOM-crashed at load (>32 GiB static KV). With Win11 Level Zero VMM Paged KV it loads and serves cleanly:

| Config | VMM Paged KV | Load VRAM | 1-Slot tok/s | Burst Agg tok/s | TTFT p50 / p99 / max (s) | Staircase Spread | Cold TTFT (s) | Quality | Drop-in (`/props` `/slots` `/tokenize` `/apply-template`) |
| --- | --- | ---: | ---: | ---: | --- | --- | --- | --- | --- |
| `12x1K` | Static (ctx=1024) | 27.15 GiB | 72.37 | 213.37 (12/12) | 0.894 / 1.186 / 1.190 | 3.07x | 0.123 | 12/12 | ALL OK (CORS+X-Client-Request-Id=OK) |
| `10x4K` | Active (VA on-demand) | 26.05 GiB | 71.56 | 192.33 (10/10) | 0.908 / 1.092 / 1.095 | 2.39x | 0.221 | 12/12 | ALL OK (CORS+X-Client-Request-Id=OK) |
| `12x4K` | Active (VA on-demand) | 26.10 GiB | 71.13 | 204.28 (12/12) | 1.021 / 1.317 / 1.321 | 2.93x | 0.218 | 52/52 | ALL OK (CORS+X-Client-Request-Id=OK) |

Fail-closed `VramBudgetExceededError` OOM preflight refusal was also verified before spawning `b70_engine` on a `10x` over-allocation.

#### P0-1 circular SWA ring proof (`a9aea74cae`, Gemma-4-26B `12x4K`, `Q8_0` KV, `mtp=0`)

- **Static SWA KV reduction:** 25 SWA layers (`W=1024`), `rows=1280` per slot (down from 4,096); `swa_ring_static_bytes=1.56 GiB` vs `swa_linear_equiv_bytes=4.98 GiB` → **3.42 GiB (`3,670,999,040 B`) saved**. 5 global layers used Level Zero VMM (`reserved=480.00 MiB VA`, `physical=0.00 MiB` at load, `page=2 MiB`).
- **Full-4K-filled simultaneous stress:** 12 unique prompts of 3,663–3,664 tokens each (**43,958** total prompt tokens, zero shared prefix) → **12/12** completions (zero OOM/errors), **12/12** global-window recall (pos ~0, 3,660+ tokens back), **12/12** circular SWA recall after >3.5× the 1,024-token window, **12/12** combined exact recall.
- **Wall / VRAM:** 28.341 s wall (`1,551.0 prompt tok/s` + `206` decode tokens); Windows dedicated VRAM 27.591 GiB after load → **28.146 GiB peak** (3.01 GiB free headroom vs 31.16 GiB total).

| Engine / Configuration | Peak / Load VRAM | 1-Slot tok/s | 12-Slot Burst Agg tok/s | TTFT p50 / max (s) | Quality | MTP |
| --- | --- | --- | --- | --- | --- | --- |
| Arcane pre-HP-2 (static linear KV) | OOM (>32 GiB) | - | - | - | - | No |
| Arcane Wave HP-4 (`b33baa26a4`, Win11 VMM only) | 26.10 GiB load (linear SWA) | 71.13 | 204.28 (12/12) | 1.021 / 1.321 | 52/52 | No |
| Arcane Wave HP-6 (`a9aea74cae`, P0-1 Circular SWA + Win11 VMM) | 28.15 GiB peak (44K live tok) | 76.20 | 223.44 (12/12) | 0.851 / 1.138 | 52/52 | No |
| `llama.cpp` Vulkan + MTP reference | ~28.90 GiB | ~85.0 (w/ MTP) | 189.30 (12/12) | 0.880 / 0.890 | 52/52 | Yes |

P0-1's 223.44 tok/s burst aggregate was **+18.0%** vs the `llama.cpp` Vulkan+MTP reference's 189.3 tok/s; median TTFT dropped 16.7% vs HP-4 (`0.851 s` vs `1.021 s`).

#### P0-2 WCB multi-slot prefill batching A/B (`f475f1d91f`, `wc_batch=1` hybrid scheduler)

`S=1` and full-chunk `>=256`-rem interiors stay on `WC` (`M=256` XMX flash-attention); `>=2` under-filled `<256`-rem chunks pack up to `sum(M_i) <= 256` into `WCB` (`B70_WIDE_WCB_MAX_SLOT_REM=256` default; `B70_WIDE_WCB=0` / `wc_batch=0` fallback).

| Metric (`12×4K`, Q8 KV, bare `PATH`) | `WCB OFF` (`WC` control) | `WCB ON` (HP-7 hybrid) | Delta vs `WC` | `llama.cpp` Vulkan+MTP (ref) |
| --- | ---: | ---: | ---: | ---: |
| Short-Burst Aggregate Decode | 220.47 tok/s | **293.71 tok/s** | **+33.2%** | 189.3 tok/s (`+55.2%` Arcane) |
| Short-Burst TTFT p50 / max | 0.8906s / 1.1768s | **0.5296s / 0.5312s** | **-40.5% / -54.9%** | 0.88s / 0.89s |
| Short-Burst Staircase Spread | 3.76x | **1.22x** | **-67.6%** | ~1.20x |
| 1-Slot Decode (`S=1` stays on `WC`) | 76.0 tok/s | **75.79 tok/s** | Parity | ~85 tok/s (with MTP) |
| Quality Suite | 1/1 | **52/52** | 100% PASS | 52/52 |
| Peak B70 VRAM (`12×4K` full stress) | 28.147 GiB | **28.147 GiB** | `0.00 GiB` delta | ~28.9 GiB (`-0.75 GiB` Arcane) |
| FULL-4K `12×4K` (`43,958` unique tok, 0 shared) | 28.353s (`1550.4 p-tok/s`) | **30.154s** (`1457.8 p-tok/s`) | `+6.4%` wall (5 tail WCB steps on `1058` tail tok) | — |
| FULL-4K Global + Wrapped SWA Recall | 12/12 | **12/12** | **12/12 exact reply parity** | — |
| `12×1K` Short-Burst (`WCB ON`) | 213.37 tok/s (HP-4 ref) | **284.14 tok/s**, TTFT `0.5737s / 0.5751s` (`1.21x`) | `+33.2%` vs HP-4 | — |

Per-slot TTFT staircase with `WCB ON`: `[0.4361, 0.4689, 0.5292, 0.5292, 0.5293, 0.5296, 0.5297, 0.5302, 0.5304, 0.5305, 0.531, 0.5312]` (`1.22x` spread vs `3.76x` off). Unconditional WCB on full 256-token chunks was rejected because it regressed FULL-4K wall to 78.46s (`560.3 p-tok/s`) by splitting passes into small per-slot attention launches. Win11 unit tests 22/22 PASS, WSL serving regression 322/322 PASS, drop-in endpoints 3/3 PASS.

#### P0-3 final wave (`07c2f76d39`, P0-1 + P0-2 + P0-3, Gemma MTP on circular SWA + multi-slot `--draft`)

Drafter: `mtp-gemma-4-26B-A4B-it.gguf` (`461.8 MB`, `k=4`).

| Metric (`gemma-4-26B-A4B-it-UD-Q8_K_XL`, Q8 KV, bare `PATH`) | Arcane Win11 B70 (P0-1+P0-2+P0-3) | `llama.cpp` Vulkan+MTP (ref) | Delta |
| --- | ---: | ---: | ---: |
| `1×4K` 1-Slot Decode + MTP (`k=4` on circular SWA ring) | **102.15 tok/s** (`[96.7, 102.15, 111.02]`) | ~85 tok/s | **+20.2% Arcane** |
| `1×4K` Wrapped-SWA `3,087`-tok Recall (`>3×` the 1,024-token window + MTP) | **PASS** (`global + local`) | — | Verified |
| `1×4K + MTP` Peak B70 VRAM | **26.702 GiB** | — | About 4.46 GiB free (31.16 − 26.702 GiB) |
| `12×4K --draft` Burst Aggregate (`WCB ON`) | **293.32 tok/s** (`12/12`) | 189.3 tok/s | **+55.0% Arcane** |
| `12×4K --draft` Burst TTFT p50 / max | **0.5264s / 0.528s** (`1.22x`) | 0.88s / 0.89s | **-40.2% Arcane** (p50) |
| `12×4K --draft` Serial Slot-0 MTP (`temp=0.05`, same server) | **112.56 tok/s** (`96` tok, TTFT `0.1117s`) | ~85 tok/s | **+32.4% Arcane** |
| `12×4K --draft` Quality Suite | **52/52** | 52/52 | 100% PASS |
| `12×4K --draft` FULL-4K Stress (`43,958` unique tok) | **30.173s** (`1456.9 p-tok/s`, `12/12` recall, **`12/12` exact parity** vs HP-7 `WC`) | — | Verified |
| `12×4K --draft` Peak B70 VRAM (incl. 461.8 MB MTP drafter) | **28.583 GiB** | ~28.9 GiB | **-0.32 GiB Arcane** |

Win11 portable unit tests 42/42 PASS; WSL full serve + planner + P0-3 suite 584/584 PASS (14 skipped); drop-in endpoints (`/slots`, `/tokenize`, `/apply-template`) 3/3 PASS. On this intermediate wave binary, bare-PATH `arcane.exe --version` and `b70_engine.exe --version` returned `rc=0` with `Arcane v2.10-universal`; the final v2.12 ZIPs must print `Arcane v2.12-universal` (checklist in Section 2).

## 4. Server/API & Wave HP-1..HP-3 Drop-In Upgrades

- **`GET /props` and llama-server drop-in surface:** `/props` joins `/slots`, `/tokenize` and `/apply-template` in the drop-in endpoint set (`ALL OK` on the Win11 VMM baseline; 3/3 pass on `/slots`, `/tokenize`, `/apply-template` in later waves). Claude Code (`/v1/messages`), Codex CLI non-stream + SSE (`/v1/responses`), and OpenAI chat completions (`/v1/chat/completions`) all passed live smoke checks.
- **CORS and request tracing headers:** CORS support covers `X-Client-Request-Id` (verified `CORS+X-Client-Request-Id=OK` on all baseline configs), request-ID propagation via `X-Request-Id`, and Private Network Access (PNA) preflight handling for browser clients reaching local servers.
- **VRAM preflight (including safetensors launches):** Memory-budget preflight estimates model weight footprint (including safetensors-based loads) plus KV/cache reservations and raises fail-closed `VramBudgetExceededError` before spawning `b70_engine` when a launch exceeds VRAM budget (verified on a `10x` over-allocation), avoiding load-time OOM crashes.
- **Qwen4 template compatibility:** The server includes a built-in ChatML fallback for Qwen4 models without a chat template. The Linux Qwen4 run verified streaming and completion-token counts.
- **LoRA and P2P server flags/endpoints (`f54261f1da` / `79ac3ffc2d`):** `universal_server.py` forwards repeatable `--lora PATH[:SCALE]` in order (`"lora"` added to `_SINGLE_MODEL_FLAGS` so Studio mode rejects `--lora`; PR #539 zone `L5764–6230` untouched). For encrypted P2P bridging, `GET /v1/p2p/peers` exposes discovered peers on the local proxy (HTTP 200 with `peer_count=1` and model/lane/allowlist metadata in the live Phase 1B discovery probe; the post-benchmark probe ran after proxy SIGTERM, so no post-run RTT sample exists — non-finite `ewma_rtt_ms` is covered by unit tests as JSON `null`). `--zero-archive` defaults on (`--no-zero-archive` disables it) and provider/proxy state dirs default to fresh `0700` directories under `/dev/shm` on Linux when writable/searchable (system temp fallback otherwise). The P2P overhead deltas above reflect polling plus inference and buffered SSE, not an isolated network-latency speedup.
- **SSE timings & logprobs warning:** Under speculative decoding (DFlash/MTP), several verified tokens can arrive in one burst and prediction work can precede first visible text. Consequently SSE `decode_tps` (`(ct − 1) / (last − first)` across content/reasoning events), server `timings.predicted_per_second` (`≈ 1000 × predicted_n / predicted_ms`), and wall-clock `ct / (wall − ttft)` measure different intervals and can diverge sharply. Example (Muse T1): SSE `decode_tps` = **1787.1**, server `timings.predicted_per_second` = **335.3286**, whole-turn average = **26.07** tok/s; Inkling T1 SSE was **1688.7** vs server **206.6108** tok/s. Consumers inspecting logprobs or timing diagnostics should prefer the server's raw prediction fields/counts and not interpret SSE burst rates, inferred text spans from rounded rates, or logprobs timing side fields as sustained decode speed.

## 5. Known Notes / Honest Caveats

- **Gemma-4-26B vision on TurinD8: SKIPPED.** `--vision --slots 2` was skipped on `steve-TURIND8-2L2T` because the host lacked a Gemma-4-26B `mmproj`; the only projector available in cold storage was for 12B and risked a dimension mismatch. Gemma text/MTP/capacity results do not certify 26B multimodal vision.
- **`universal_server.py` child `LD_LIBRARY_PATH` injection:** Although the v2.12 server parent runs cleanly under `env -i` with no `LD_LIBRARY_PATH` and `bin/arcane` needs none thanks to `RUNPATH=[$ORIGIN/../lib]`, `_prepend_bundled_lib_dir` (`universal_server.py`, line 13560 in the release capture) prepends `<PKG>/lib` to `LD_LIBRARY_PATH` when spawning the child engine. Process-environment readings confirmed `<PKG>/lib` in the child on Qwen 24K, Gemma MTP/Qwen4, Inkling/Muse and MiniCPM-o runs. The Gemma 10×4K/12×4K receipt recorded `ld_library_path=null` on the parent only and did not independently capture the child environment.
- **`dmesg` unavailable to unprivileged Linux runs:** Independent `dmesg` fault deltas were not readable (`dmesg_fault_delta: null` in every Linux receipt). Kernel-fault evidence comes from the kernel journal (`journal_fault_delta=0` across all Linux runs).
- **Win11 v2.12 ZIPs and final version stamp pending:** Final `bmg_g31` and `xelpg` Win11 v2.12 ZIPs and their release checksums are pending (`[PENDING_WIN11_BUILD]`). Win11 performance numbers were measured on pre-release wave ZIPs/commits; the P0-3 wave binary still reported `Arcane v2.10-universal` from `--version`. Bare-PATH `env -i`-equivalent cleanliness and `--version` output `Arcane v2.12-universal` are fully verified on Linux only until the AI-5090 checklist is completed.
- **Compressed KV and diagnostic scope:** Qwen 24K, Gemma 4K/MTP, Qwen4 and Muse runs used compressed `Q8_0` KV (Inkling and MiniCPM-o used FP16 KV). Compressed-KV results are not presented as full-16-bit KV defaults. Warm prefix-cache tests measure host-cache/snapshot reuse, not cold prefill throughput. Only the specified recall strings, quality suites and exact-reply checks listed above were gated; HTTP 200 alone establishes request completion only. The MiniCPM-o vision `ok` flag also requires a clean stop and correct quadrant colors. Inkling/Muse v2.11 comparisons used different prompt lengths and context capacities (25,453 and 56,797 cold prompt tokens at 32K/64K context vs 8,986 and 8,984 at 32K here) and are not apples-to-apples speed baselines. The Qwen 24K regenerated corpus also differed slightly between runs (T1 23,661 vs 23,679 prompt tokens).

## 6. Receipt Index

All linked receipts live under `results/` in this repository:

- Qwen3.8-27B 24K prefix cache (Linux 1× B70): [`results/arcane-v212-qwen38-27b-24k-cache-1xb70-turind8.md`](../../results/arcane-v212-qwen38-27b-24k-cache-1xb70-turind8.md)
- Gemma-4-26B 12×4K / 10×4K VMM capacity (Linux 1× B70): [`results/arcane-v212-gemma4-26b-12x4k-1xb70-turind8.md`](../../results/arcane-v212-gemma4-26b-12x4k-1xb70-turind8.md)
- Gemma-4 P0-3 MTP and Qwen4 decode/reuse (Linux 1× B70): [`results/arcane-v212-p03-mtp-vision-qwen4-1xb70-turind8.md`](../../results/arcane-v212-p03-mtp-vision-qwen4-1xb70-turind8.md)
- Inkling-2-Mini and Muse-Glimmer-1.5 reuse (Linux 1× B70): [`results/arcane-v212-inkling-muse-1xb70-turind8.md`](../../results/arcane-v212-inkling-muse-1xb70-turind8.md)
- MiniCPM-o 5.5 vision and realtime (Linux 1× B70) · [`results/arcane-v212-minicpmo-1xb70-turind8.md`](../../results/arcane-v212-minicpmo-1xb70-turind8.md)
- Win11 P0-1 circular SWA KV ring (`AI-5090`): [`results/win11-b70-p0-1-swa-ring-ai5090.md`](../../results/win11-b70-p0-1-swa-ring-ai5090.md)
- Win11 P0-2 WCB prefill batching (`AI-5090`): [`results/win11-b70-p0-2-wcb-ai5090.md`](../../results/win11-b70-p0-2-wcb-ai5090.md)
- Win11 P0-1+P0-2+P0-3 final wave (`AI-5090`): [`results/win11-b70-p0-3-final-ai5090.md`](../../results/win11-b70-p0-3-final-ai5090.md)
- Win11 zero-oneAPI smoke & VMM baseline (`AI-5090`): [`results/win11-b70-vmm-smoke-and-envelope-ai5090.md`](../../results/win11-b70-vmm-smoke-and-envelope-ai5090.md)
- Ajax-9B GGUF LoRA on `steve-b70s`: [results/ajax9b-gguf-lora-steve-b70s.md](../../results/ajax9b-gguf-lora-steve-b70s.md)
- Encrypted P2P bridge live on 1× B70: [results/arcane-p2p-bridge-live-1xb70-turind8.md](../../results/arcane-p2p-bridge-live-1xb70-turind8.md)
