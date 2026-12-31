# Arcane v2.11-universal — release notes

`models: opus=W8D kimi=W8D astra=W8D carbon=W8D`
`playbook: no-change(release packaging, strict receipt audit, and release notes)`

Arcane is the lab's inference engine for Intel Xe2 (Arc Pro B70). It needs the Intel GPU driver and ships its own SYCL runtime, with no Intel oneAPI installation required. **`v2.11-universal`** ships 262 commits after `v2.10-universal`, adding `19.3×` standalone TTS Talker and `8.16×` standalone CausalVocoder speedups for MiniCPM-o 5.5 speech, the complete Waves 1–7 MiniCPM-o 5.5 vision pipeline (GPU preprocessing, XMX ViT fusion, SHM RGB ring, zero-VRAM exact per-slice temporal cache, and `/v1/realtime` WebSocket video adapter), 6× B70 pure-AST verified goodput and long-context coding-agent proofs across all five flagship models, `#810` `38.6×` lower-jitter hot-swap, `#804` host-cache auto-clamping, and server/CLI hardening (`#812`–`#816`).

The bundle comes from annotated tag **`arcane-v2.11-universal`** (`5111ab3080cc9ba3d560b019d7b8ae23b060e462`).

## Highlights

### 1. MiniCPM-o 5.5 Speech (Stage 5A–5F)

All four speech components were optimized on Arc Pro B70 with strict `#790` scope separation between standalone component measurements and integrated live omni turns (`DIFF=0` GPU faults across every ABBA gate):

| Component / Stage | Baseline (`Stage 4B` / prior) | `v2.11-universal` (`Stage 5D–5F`) | Speedup / RTF | Parity & Scope |
| --- | ---: | ---: | ---: | --- |
| TTS Talker standalone (`unit_25`, 1.0 s audio) | `534.03 ms` (`40.66 ms` in 5A) | **`27.63 ms`** (`0.967 ms/code`, `400.8 GB/s`) | **`19.33×` vs 4B** (`1.47×` vs 5A, `RTF 0.0276`) | `25/25` ref codes; `0/0/0` standalone `.ze_info` ([5D](../../results/minicpmo55-stage5d-tts-talker.md)) |
| Integrated live `TTS_UNIT` (Card-0 full omni) | `51.81 ms` (5C) / `109.59 ms` (5A) | **`34.56 ms`** even-$N$ median | **`1.50×` vs 5C** (`3.17×` vs 5A) | `24/25` live codes (scoped pass), `all_reps_identical=true` ([5D](../../results/minicpmo55-stage5d-tts-talker.md)) |
| Token2Mel standalone (`3.16 s` speech) | `101.5 ms` (4B) | **`34.01 ms`** turn median | **`RTF 0.0108`** (`92.9×` real-time) | Close-FP32 oracle parity ([5E](../../results/minicpmo55-stage5e-token2mel.md)) |
| CausalVocoder standalone (`3.16 s` speech, 3-pass scaled-FP16 XMX `Conv1d`) | `122.11 ms` (4B) / `28.46 ms` (5C) | **`14.97 ms`** turn median | **`8.16×` vs 4B** (`1.90×` vs 5C, `RTF 0.00474`, `211×` real-time) | `cos=0.9999999991`, `rmse=3.16e-6`, `0/0/0` standalone `.ze_info` ([5F](../../results/minicpmo55-stage5f-vocoder.md)) |
| Integrated live `token2wav_ref` (`3.16 s` WAV incl. Token2Mel + `4.53 ms` WAV write) | `100.79 ms` (5D) / `73.34 ms` (5E) | **`62.80 ms`** | **`1.61×` vs 5D** (`1.17×` vs 5E, `RTF 0.0199`, `50.3×` real-time) | `cos_vs_oracle_wav=0.9999999493`, `DIFF=0` faults ([5F](../../results/minicpmo55-stage5f-vocoder.md)) |

Standalone component speedups are reported separately from integrated live latencies (`#790` — never multiply component speedups).

Receipts: [5A](../../results/minicpmo55-stage5a-tts-talker.md) · [5B1](../../results/minicpmo55-stage5b1-vocoder.md) · [5B2](../../results/minicpmo55-stage5b2-token2mel.md) · [5C](../../results/minicpmo55-stage5c-vocoder.md) · [5D](../../results/minicpmo55-stage5d-tts-talker.md) · [5E](../../results/minicpmo55-stage5e-token2mel.md) · [5F](../../results/minicpmo55-stage5f-vocoder.md)

### 2. MiniCPM-o 5.5 Vision Pipeline (Waves 1–7, `W75M5G`–`W75M5M`) & Live E2E Gate

The bundled tarball adds two new stdlib server modules — `serve/vision_shm_ring.py` (SHM RGB ring ingress) and `serve/omni_vision_policy.py` (non-mixed video policy engine) — alongside full engine-side vision acceleration and zero-VRAM exact temporal slice caching:

- **GPU preprocessing (`W75M5I`) & XMX ViT prepack/fusion (`W75M5J`):** Balanced `1080p` sequential encode dropped from `154.67 ms` to **`96.00 ms`** (`1.60×` seq / `1.63×` cold at `157.50 ms`); `720p` hit `79.50 ms` (`1.49×`); `448×448` hit **`11.00 ms`** (`1.82×`). Lossless remained bit-exact neutral (`178.25 ms` `1080p`, `23.00 ms` `448×448`). ([W75M5I](../../results/minicpmo55-w75m5i-gpu-preproc-steve-b70s.md), [W75M5J](../../results/minicpmo55-w75m5j-vit-xmx-steve-b70s.md))
- **Thinker prefill (`W75M5K`) & picture slab / VRAM `SNAP` (`W75M5L`):** Separated `#790` `raw_frame_e2e` vs `committed_turn` FPS on fresh full-detail ABBA legs:
  - Balanced: `1080p` **`2.56 FPS` raw E2E / `1.31 FPS` committed** (`390.11 ms` fed); `720p` **`5.18 / 2.15 FPS`**; `448×448` **`16.68 / 3.56 FPS`** (`59.95 ms` fed).
  - Lossless: `1080p` **`1.70 / 1.03 FPS`** (`588.28 ms` fed); `720p` **`3.28 / 1.71 FPS`**; `448×448` **`12.71 / 3.34 FPS`** (`78.68 ms` fed). ([W75M5K](../../results/minicpmo55-w75m5k-thinker-prefill-steve-b70s.md), [W75M5L](../../results/minicpmo55-w75m5l-picture-slab-vram-snap-steve-b70s.md))
- **Zero-VRAM exact temporal slice cache (`W75M5M`) & 4-suite live E2E gate (`5111ab3080`, Card 0):**
  - Direct 8-frame `1920×1080` screen-share encode: Balanced **`94.43 → 51.29 ms`** (`19.50 FPS` encode / `18.28 FPS` wall, **`1.84×`**), Lossless **`177.43 → 83.71 ms`** (`11.95 FPS` encode / `11.49 FPS` wall, **`2.12×`**), `42` slice hits / `30` misses, **`8/8` bit-exact token parity**, **`+0.00 MiB` VRAM** (`8K=22,031.04 MiB`, `131K=24,431.05 MiB` = `23.86 GiB < 27.5 GiB`).
  - **Suite A (`#797`):** `pipe_I` & `pipe_IS` SHM both **PASS** (`9→1` and `1→9` collisions rejected, `cap=1/4/9` rows `66/246/578` exact, multi-turn OK).
  - **Suite B (`#795`):** `18/18` non-mixed cohorts (`pipe_I`, `pipe_IS`, `http` × `cap=1/4/9` × `ocr_ui`/`photo_synthetic`) **PASS** (`fresh_full_detail cap9` `raw_e2e=3.81–4.55 FPS`, `committed=0.87–0.99 FPS`).
  - **Suite C (`W75M5M`):** `3` strictly separated policies (`full` default `1,152.64 ms`, `exact_slice_cache` opt-in lossless `1,113.37 ms` with `42/72` per-slice hits, `adaptive_overview` opt-in non-lossless `1,007.81 ms`), mixed-scope conflation guard verified.
  - **Suite D (`#796`):** `/v1/realtime` WebSocket `MiniCpmOEngineVideoAdapter` **`5/5` checks PASS** (ordered frames + live `prompt_id_proof_verified=True`, stale-frame backpressure, cancellation & recovery, session reset epoch isolation with `negative_leakage_ok=True`, cache turnover). ([W75M5M live report](../../results/minicpmo55-w75m5m-slice-cache-realtime-e2e-steve-b70s.md))

### 3. Five-Model 6× B70 Pure-AST Verified Goodput Leaderboard (`#805`)

All five flagship models were qualified on 6× Arc Pro B70 (`steve-TURIND8-2L2T`) under the `#805` Python class AST-verified goodput workload (`ast.parse` + class-name checks, `0` new GPU faults, clean `SIGTERM` drain):

| Model & Configuration | Burst Size | Aggregate Goodput (Total / Pass-Only) | AST Pass | Tasks/s | User p50 | Notes & Scope |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| **Qwen4-35B-A3B-XeBit4** + DBlaze-V4 (6× TP1, `s8`) | `96` reqs | **`5,192.71` / `5,192.65 tok/s`** | `96/96` (`rsn0=96/96`) | `35.982` | `143.07 tok/s` | Matched `1x→2x→4x→6x` DP ladder: `881.41 → 1,691.06 → 3,055.92 → 5,192.71 tok/s` (`208/208` AST PASS) ([6x](../../results/qwen4-35b-a3b-xebit4-6x-tp1-ast-verified-goodput-turind8.md), [ladder](../../results/qwen4-35b-a3b-xebit4-1x-2x-4x-6x-scaling-turind8.md)) |
| **Inkling-2-Mini** (6× TP1, `s16`) | `96` reqs | **`2,182.65` / `2,182.72 tok/s`** | `96/96` (`rsn0=0/96`) | `6.036` | `32.25 tok/s` | `s8` burst48: `1,464.03 tok/s` (`48/48` AST PASS); `#813` shortens reasoning rather than eliminating to `rsn=0` ([receipt](../../results/inkling-2-mini-6x-tp1-verified-goodput-turind8.md)) |
| **LFM2.5-24B-A2B** + DSpark (6× TP1, explicit-spec) | `24` reqs | **`1,208.50` / `1,208.50 tok/s`** | `24/24` | `8.021` | `253.76 tok/s` | Prompt-dependent: plain 6× burst24 is `802.99` total / `740.26` pass-only (`23/24`), whereas DSpark `k=7` regresses to `626.13` total / `488.07` pass-only on terse prompts (`0.78×`, break-even `al~4.7–4.8`) ([DSpark](../../results/lfm25-24b-dspark-6x-tp1-verified-goodput-turind8.md), [plain](../../results/wavefq-fr-lfm25-thinking-off-goodput-turind8.md)) |
| **Muse-Glimmer-1.5-30B** (6× TP1, `s8`, `kv=f16`) | `96` reqs | **`1,195.00` / `1,194.97 tok/s`** | `96/96` (`rsn0=0/96`) | `6.804` | `31.16 tok/s` | ATEM maps `enable_thinking=False` to `'low'` (compact reasoning); 144-req 48-slot chaos soak `138/138` (`100%`), `0` resets ([AST](../../results/muse-6x-tp1-ast-verified-goodput-turind8.md), [chaos](../../results/muse-6x-144req-48slot-chaos-soak-turind8.md)) |
| **DeepSeek-V4.1-Flash 748B** (6× EP6, `s64`, `fp4` KV) | `64` reqs | **`487.30` / `487.31 tok/s`** | `64/64` (`rsn0=64/64`) | `3.199` | `11.19 tok/s` | `3.28×–4.11×` over 4× EP4 (`112.50` / `118.66 tok/s`, `96/96` AST PASS) because +64 GiB VRAM removes EP4 NVMe expert offload ([EP6](../../results/dsv41-ep6-ast-verified-goodput-turind8.md), [EP4](../../results/wavefv-daemon-spec-and-4x-ep4-ast-turind8.md)) |

### 4. Flagship `#805` Long-Context Coding-Agent Ladders & Prefix Cache Proofs

All five flagship models were tested on multi-turn long-context coding-agent ladders (`T1` cold audit → `T2` warm codegen AST `24/24` → `T3` warm `report_defect` tool call):

- **DeepSeek-V4.1-Flash (6× EP6 & 4× EP4):**
  - 6× EP6 256K (`HC=1024 MiB`): `T2=127.55×` (`616.54 ms`, `99.92%` cached, `98.88 tok/s`), `T3=122.19×` (`643.61 ms`, `99.82%` cached, `125.79 tok/s`).
  - 6× EP6 504K warm (`HC=2560 MiB`): **`T2=132.36×`** (`1,344.70 ms`, `99.96%` cached, `77.70 tok/s`), **`T3=200.98×`** (`885.60 ms`, `99.95%` cached, `115.33 tok/s`), `3/3` `#805` PASS + `DSML CONTRACT_PASS` ([receipt](../../results/dsv41-ep6-504k-warm-805-turind8.md)).
  - 4× EP4 64K / 252K (`HC=2048 MiB`): `6/6` `#805` PASS; 252K `T2=169.71×` (`1,370.60 ms`, `99.92%` cached), `T3=158.93×` (`1,463.56 ms`, `99.90%` cached) ([receipt](../../results/dsv41-ep4-64k-252k-805-verified-turind8.md)).
  - 6× EP6 Auto-DSpark `k=5` vs Plain A/B (`4K/32K/64K`, `12/12` `#805` PASS): **`3.10×–3.76×` decode speedup** (`35.02–38.10 → 109.71–142.20 tok/s`), **`6/6` SHA-256 bit-exact parity** ([receipt](../../results/dsv41-ep6-dspark-vs-plain-coding-turind8.md)). Also verified bit-exact FP4 + DSpark `s5` at `504K` (`62.84 tok/s`, `2.48×`) and `1M` (`50.66 tok/s`, `2.58×`) ([receipt](../../results/deepseek41-fp4-dspark-504k-1m-and-ep4-turind8.md)).
- **Qwen4-35B-A3B-XeBit4 (1× Card-4, `HC=2048 MiB`):** **`9/9` `#805` PASS** across `32K / 64K / 120K` (`rsn=0`), `T2` warm TTFT **`10.04× / 12.01× / 15.25×`** (`421.0 / 729.8 / 1,230.5 ms`, `99.42%–99.84%` cached, `449.58–484.06 tok/s` decode, `AST 24/24`), and `T3` `report_defect` `CONTRACT_PASS` at all three rungs ([receipt](../../results/qwen4-35b-a3b-xebit4-1x-longctx-coding-ladder-turind8.md)).
- **Muse-Glimmer-1.5 (1× vs 2× TP2, `32K/64K/120K`):** `24/24` turns; `32K` `T2=42.7×` (1×) / `34.2×` (TP2); `64K` `T2=60.4×` / `46.6×`; exposed `#811` self-eviction at `120K hc=2048` (`1.0×`) and proved **`78.1×` (1×) / `58.0×` (TP2)** warm TTFT with `hc=3600 MiB` ([receipt](../../results/muse-longctx-coding-ladder-turind8.md)).
- **Inkling-2-Mini (1× Card-4, `HC=2560 MiB`, `INK_SNAP_MAX_MB=2560`):** Warm snap achieved **`30.12×` (32K, `909.3 ms`)** and **`46.01×` (64K, `1,353.6 ms`)** warm TTFT (`99.17% / 99.59%` cached, `192.00 / 167.69 tok/s`, `AST 24/24` + 64K `report_defect` `CONTRACT_PASS`). Surfaced `INK_SNAP_MAX_MB` budget independence (`#815`) and the `32k_T3` phantom leading empty tool-call framing issue (`#816`) ([receipt](../../results/inkling-2-mini-card4-warm-snap-805-turind8.md)).
- **LFM2.5-24B-A2B (1× Card-4, Plain vs DSpark `k=5`, `32K/64K`):** Plain outperformed DSpark `k=5` by **`3.38×` TTFT / `3.43×` T1 decode** at 32K (`114.46 tok/s`, `AST 24/24`) and **`4.95×` TTFT / `10.84×` T1 decode** at 64K (`93.10 tok/s`, `AST 24/24`). *Disclosed caveats:* `0%` host prefix cache hits across `32K/64K` (`#817`: CPU oracle reproduces a plausible transient `<think></think>\n` think-tail mismatch; native cause and fix pending — not restored in shipped `621bfc1c` at `5111ab30`) and `T3` `report_defect` emitted tag-framed/plain-text output rather than parsed JSON `tool_calls` ([plain](../../results/lfm25-24b-card4-plain-warmcache-805-turind8.md), [DSpark](../../results/lfm25-24b-card4-longctx-805-turind8.md)).

### 5. Co-Residency, `#810` `38.6×` Hot-Swap & Server/CLI Hardening (`#804`, `#812`–`#816`)

- **`#810` Zero-Jitter Hot-Swap & 3-Model Soak:** Swapping Muse while serving live Omni WebSocket turns reduced worst-case Omni latency from `8,244.43 ms` to **`213.66 ms` (`38.59×` lower max; `p50=73.07 ms`, `p95=88.51 ms`)**, with post-swap Muse at `74.53 tok/s` ([receipt](../../results/waveey-hotswap-zero-jitter-6x-turind8.md)). A 3-model concurrent mixed soak passed **`213/213` (`100%`)** normal requests with `6/6` TCP RSTs isolated and `0` cross-model errors ([receipt](../../results/3model-concurrent-mixed-soak-turind8.md)).
- **`#804` Host-Cache RAM Budget Auto-Clamp:** 6× B70 launches automatically clamp per-replica host prefix cache (`planner_auto`, `448 MiB/replica`, `2,688 MiB` aggregate, `660 MiB` headroom) while honoring explicit user overrides and scrubbing inherited child env vars ([auto-clamp](../../results/waveew-6x-autoclamp-live-turind8.md), [seal](../../results/wavefg-live-804-810-verify-turind8.md)).
- **Server & CLI fixes (`#812`–`#816`):**
  - `#812` / `#813`: Unified thinking-off aliases (`reasoning_effort="none"`, `enable_thinking=False`) across LFM2.5 (`3/3` Card-4 AST PASS, `rsn=0`, `150.07–155.04 tok/s`), Inkling-2-Mini, and Muse-Glimmer-1.5.
  - `#814`: `b70d --spec` propagation verified end-to-end on Card 4 (`24/24` AST PASS, invalid `spec=8` returns HTTP `400` without crashing daemon).
  - `#815`: `b70 plan` surfaces `INK_SNAP_MAX_MB` alongside `B70_HOST_CACHE_MB` for Inkling-2 warm prefix snapshots.
  - `#816`: `InklingStreamSplitter` preserves all quoted control markers inside JSON tool strings across streaming/non-streaming; adds opt-in `strict_tool_call_required` body flag / `X-Arcane-Strict-Tool-Calls` header / `ARCANE_STRICT_TOOL_CALL_REQUIRED=1` env var (default `False`, zero unrequested breaking change).
  - **Graceful `SIGTERM` drain:** Verified across all flagship models (`0.414 s–3.418 s`, `rc=0`, `0` orphan processes, `0` new kernel GPU faults).

`b70` CLI changes arrive when you rerun the `b70` install/update command. They are not inside this Linux x86_64 Arc Pro B70 (`BMG-G31`) runtime tarball.

## Download

| | |
| --- | --- |
| Tag | `arcane-v2.11-universal` (annotated tag -> exact commit `5111ab3080cc9ba3d560b019d7b8ae23b060e462`) |
| Asset | [`arcane-v2.11-universal-bmg_g31-ubuntu2404-x86_64.tar.gz`](https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.11-universal/arcane-v2.11-universal-bmg_g31-ubuntu2404-x86_64.tar.gz) |
| Size | `90,333,151` bytes (`86.15 MiB`) |
| SHA-256 | `7a09d6b5e88dbb10cfc49fed444bd4627202cfabdecadf26ee904a25e4e2f3b7` |
| `manifest.json` SHA-256 | `cedc9af3ded94e8b8cbc2483e7c22978668e012d965b161ade2f578247b1ef41` (`6,037` bytes) |
| `SHA256SUMS.txt` SHA-256 | `773d0d5c4a846882b144b42bc6fc789a424ac444cb4dbaa5ab7e482cc219f0a6` (`202` bytes) |
| `bin/arcane` SHA-256 | `621bfc1ca1f6ef404676b62a46d1151b387aaa978dee45d96bb137106b31deba` (`299,541,528` bytes, `75` images, `6,583` kernels, `19/17/42`) |
| `bin/arcane_ltx25` SHA-256 | `ac8817d4f80d0da13f9c75db027b95b1c1f508ba6564a49aaecaebf89075b805` (`2,824,144` bytes) |
| `bin/arcane_minimax_h3` SHA-256 | `5a7f8219968fc8e066ab5ad60b7bb211178c78db496a554cfc6b0b6b1a694a9f` (`2,960,136` bytes) |
| `bin/arcane_tokenizer` SHA-256 | `bdd9653a6221ed9c8cf0d416dd0ac2935394241c0656a39e79b0056f480bed79` (`375,440` bytes, byte-identical to v2.10) |
| `serve/universal_server.py` SHA-256 | `e0245b141e395c01589b04cbcc74ddf14ea78e74a99f0f1d6eeaffd7ed599c52` (`912,224` bytes) |
| `serve/audio_helper_server.py` SHA-256 | `3fbed2fef38f09d4e09741414db259f3cb66cc965b247a4ad6e090c58d322f3f` (`38,673` bytes) |
| `serve/tts_helper_server.py` SHA-256 | `ac9e674ab592dcd566e4e6d7f13092f03a695e3486e5acf7d66a8280b73d9684` (`95,662` bytes) |
| `serve/host_ram.py` SHA-256 | `608c4ec7eca58cf4151b974be61855563776ed73ee1cd4e40ec2d9b6a562316f` (`90,901` bytes) |
| `serve/residency.py` SHA-256 | `e82e58cf56799a22f1227a53dacd580c8b0bf413169c6ada6e54047b17b401a0` (`71,957` bytes) |
| `serve/ws_stdlib.py` SHA-256 | `fa944b938f6757240a3c2d2cdb453be9d36a2a0d85c1afc17894bf897dc3c76c` (`32,760` bytes) |
| `serve/realtime_bridge.py` SHA-256 | `d00962d0f6856a77a0c696e45e7035dbdc3eaf903110cdca25693082ee6c492b` (`127,474` bytes) |
| `serve/vision_shm_ring.py` SHA-256 | `f1d262e5d1a20774e4b1ea631434bd99f61df00d918e4f11ec9857aca7c1bde7` (`69,480` bytes, new in v2.11) |
| `serve/omni_vision_policy.py` SHA-256 | `756b2b0cca0a7abf1ad11333ac44dad50db2202ab772e7f5f61ff260c1d30e7a` (`104,633` bytes, new in v2.11) |
| Release page / checksums / manifest | [Tag page](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v2.11-universal) · [SHA256SUMS.txt](https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.11-universal/SHA256SUMS.txt) · [manifest.json](https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.11-universal/manifest.json) |
| Machine-readable receipts | [`arcane-v2.11-universal-release-receipts.json`](arcane-v2.11-universal-release-receipts.json) · [`arcane-v2.11-universal-env-i-smoke-turind8.json`](../../results/arcane-v2.11-universal-env-i-smoke-turind8.json) · [`minicpmo55-w75m5m-slice-cache-realtime-e2e-steve-b70s.json`](../../results/minicpmo55-w75m5m-slice-cache-realtime-e2e-steve-b70s.json) |

## Verification

- **Tag provenance (`#731`):** Annotated tag `arcane-v2.11-universal^{commit}` dereferences directly to `5111ab3080cc9ba3d560b019d7b8ae23b060e462`.
- **Two-machine live verification (`steve-b70s` Card 0 + `TurinD8` Card 4 `env -i`):**
  - **`steve-b70s` Card 0 (`W75M5M` live 4-suite E2E on exact shipped `bin/arcane` `621bfc1c...`):** All 4 suites A/B/C/D **PASS** (`394/394` arithmetic + `57/57` vision strict audit checks, `0` path leaks, `dmesg DIFF=0`, dual read-only v3 audits `P0=0 P1=0`, `.ze_info` `75` images / `6,583` kernels / `19/17/42`, `env-check --no-allowlist` `0/69`, TU coupling `0` violations). ([report](../../results/minicpmo55-w75m5m-slice-cache-realtime-e2e-steve-b70s.md))
  - **`TurinD8` Card 4 (`0000:a3:00.0`, strict `env -i` zero-oneAPI release tarball smoke, [`49d0c16ead`](../../results/arcane-v2.11-universal-env-i-smoke-turind8.md)):**
    - Checksums: release root `2/2` + internal `29/29` `SHA256SUMS.txt` **OK** (tarball `7a09d6b5...`, manifest `cedc9af3...`, `bin/arcane` `621bfc1c...`).
    - Offline `env -i PATH=/usr/bin:/bin`: `scripts/smoke-test.sh` **PASS (`rc=0`)**, **`0` `/opt/intel/oneapi` leaks**, **`0` missing `.so`** with `LD_LIBRARY_PATH=<pkg>/lib`, **`9/9` `serve/*.py` modules** import cleanly under `python3 -I -B`. *(Non-blocking polish note: `bin/arcane` has no ELF `RUNPATH=$ORIGIN/../lib` unlike `arcane_ltx25`/`arcane_minimax_h3`; both `scripts/on-card.sh` and `scripts/smoke-test.sh` export `LD_LIBRARY_PATH=<pkg>/lib`.)*
    - Live Card-4 `env -i` inference (`MiniCPM-o-5_5-Q4_K_M.gguf`, `lossless`, `kv=f16`): `/health` HTTP `200` (`status="ready"`) in `10.01 s`, `r4=20.136 GiB`; `/v1/chat/completions` HTTP `200` (`pt=27`, `ct=18`, `296.97 ms`, **`60.61 tok/s` e2e**, `finish_reason="stop"`); `SIGTERM` **`0.414 s` `rc=0`**, `0` orphans, `journal_fault_delta=0`.
- **Cross-receipt strict audit (`tools/v211_receipt_audit.py`):** Audited all `142` post-v2.10 JSON receipts — `142/142` strict RFC 8259 JSON, **`8,417/8,417`** arithmetic checks PASS (`0` discrepancies), **`494/494`** `#790`/`#795` vision checks PASS (`0` violations), **`134/134`** `#805` semantic checks PASS (`0` errors).
