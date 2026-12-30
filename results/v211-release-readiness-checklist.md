# Wave 8 (`arcane-v2.11-universal`) Release-Readiness Checklist

## 1. Scope Notice

- **Audit type:** Read-only release-readiness audit and execution checklist (`Wave CY`).
- **Zero release mutations performed:** No site HTML, `README.md`, `make-release.sh`, `data/arcane-live-benchmarks.json`, `cli/`, git tags, or `.github/workflows/` files were modified. No commits or tags were created or pushed.
- **Audited repository state:**
  - `HEAD`: `4b8800aa47cd413b89efdb5e50c953831adc9a13` (`Wave CX: #795 cap1/shm_publish_ms final seal + W75M5K Thinker visual prefill audit & MoE plan CPU oracle`)
  - Previous release tag: `arcane-v2.10-universal` -> `31d3740fddb94b91952d2dfc42044cdec0ec36fc` (`112` commits on `main` since tag; `101` commits since the v2.10 release-notes/site publication commit `c2395be2db`)
  - Active release tarball currently pinned in CLI/site: `arcane-v2.10-universal-bmg_g31-ubuntu2404-x86_64.tar.gz` (`96,690,255` bytes, SHA-256 `d1c71ad0a0db77ddd4aa9979aa44559125b522e95beafb6ef2eeef2ba42e87c8`)
- **Platform boundary:** The universal release tarball targets **Linux x86_64 (Ubuntu 24.04+, Intel Arc Pro B70 / BMG-G31)**. Windows 11 Intel Xe-LPG builds ([`arcane/scripts/build_windows.ps1`](../arcane/scripts/build_windows.ps1)) are built and shipped separately from the Linux `.tar.gz` (and `arcane_ltx25` / `arcane_minimax_h3` remain POSIX-only on Windows).

---

## 2. Exact File Update Matrix for Wave 8 (`arcane-v2.11-universal`)

### 2.1 Pre-Tag Release Packaging & Packaging Tests (MUST land BEFORE tagging `arcane-v2.11-universal`)

| File | Current Status on `HEAD` (`4b8800aa47`) | Auto vs Manual | Required Wave 8 Update |
| --- | --- | --- | --- |
| [`arcane/scripts/make-release.sh`](../arcane/scripts/make-release.sh) | `VERSION="v2.10-universal"` (L9); `helper_mod` loop (L242, L424, L432, L521, L529) bundles only `host_ram.py`, `residency.py`, `ws_stdlib.py`, `realtime_bridge.py`; `gguf_architectures` omits `nemochonk`; `manifest.json` omits `vision_shm_ring`/`omni_vision_policy`. | **Manual (BLOCKER)** | 1) Bump default `VERSION="v2.11-universal"`. 2) **CRITICAL:** Add `vision_shm_ring.py` and `omni_vision_policy.py` to stage copy, `smoke-test.sh` AST/import check, `manifest.json` `server` entries + capability flags, and post-tarball `py_compile`/import verify. 3) Add `"nemochonk"` to `gguf_architectures` in `manifest.json`. |
| [`scripts/make-b70-runtime-release.sh`](../scripts/make-b70-runtime-release.sh) | Legacy unified script still defaults to `VERSION="v2.7-universal"` / `TAG="arcane-v2.7-universal"` (L16–L28); `helper_mod` loop omits `vision_shm_ring.py` and `omni_vision_policy.py`; `vision_architectures` omits `minicpm5` (L467). | **Manual** | Sync `vision_shm_ring.py` & `omni_vision_policy.py` bundling/import/manifest checks, add `"minicpm5"` to `vision_architectures`, and bump default version/tag or confirm deprecation policy. |
| [`arcane/tests/test_make_release_voice_residency_cpu.py`](../arcane/tests/test_make_release_voice_residency_cpu.py) | `SERVE_MODULES` (L15) tests only the 4 pre-Wave-CL modules. | **Manual** | Add `vision_shm_ring.py` and `omni_vision_policy.py` to `SERVE_MODULES` and assert they appear in tarball + `manifest.json` + clean `-I` imports. |
| [`arcane/scripts/build_windows.ps1`](../arcane/scripts/build_windows.ps1) | Builds `arcane.exe` + `arcane_tokenizer.exe` for `bmg_g31`/`bmg_g21`/`spir64` (`-XeLpg`); `-StageRuntime` stages Intel runtime DLLs. No version string embedded. | **No change required for Linux tarball** | Keep separate from Linux `.tar.gz`; document Windows Xe-LPG milestones (`#680`, `#742`, `#568`, `#793`, Wave CR SHA-NI) as source/Windows-build improvements in release notes. |

### 2.2 Post-Build Release Notes, Receipts & CLI Catalog (Update AFTER tarball is built, tagged, verified, and uploaded to GitHub Releases)

| File | Current Status on `HEAD` (`4b8800aa47`) | Auto vs Manual | Required Wave 8 Update |
| --- | --- | --- | --- |
| `docs/release-notes/arcane-v2.11-universal.md` *(NEW)* | Latest is [`docs/release-notes/arcane-v2.10-universal.md`](../docs/release-notes/arcane-v2.10-universal.md). | **Manual** | Author v2.11 release notes with exact tag commit SHA, tarball/manifest/binary/serve SHA-256s, `.ze_info` diff vs v2.10, zero-oneAPI Card smoke receipts, and verified post-v2.10 ledger (Section 3). |
| `docs/release-notes/arcane-v2.11-universal-release-receipts.json` *(NEW)* | Latest is [`docs/release-notes/arcane-v2.10-universal-release-receipts.json`](../docs/release-notes/arcane-v2.10-universal-release-receipts.json). | **Manual** | Author machine-readable JSON matching `sync_arcane_site_data.py` schema (`wave`, `version: "v2.11-universal"`, timezone-aware `timestamp_utc`, `status: "passed"`, `total_new_gpu_faults: 0`, `tag`, `commit`, `commit_full`, `asset`, `binaries` incl. `vision_shm_ring_py` & `omni_vision_policy_py`, `zero_oneapi_smoke`, `fixes_included`). |
| [`cli/b70_cli/catalog.py`](../cli/b70_cli/catalog.py) | `B70_RUNTIME_RELEASE` (L22–L40) pinned to `arcane-v2.10-universal` / `d1c71ad0...` / `96690255` B; `ARCANE_ARCHIVE_CAPS` (L46–L78) ends at `arcane-v2.10-universal`; `minicpm-o-5.5` entry (L455–L475) cites Stage 3C/4B. | **Manual** | Update `B70_RUNTIME_RELEASE` (`tag`, `version`, `asset_name`, `asset_url`, `asset_sha256`, `asset_bytes`, `manifest_url`, `checksums_url`) to `arcane-v2.11-universal`; **append** new `("arcane-v2.11-universal", "<sha256>")` entry to `ARCANE_ARCHIVE_CAPS` (**do NOT delete** historical `v2.1`–`v2.10` entries); optionally refresh `minicpm-o-5.5` summary with W75M5A–5F speech speeds. |
| [`cli/b70_cli/__init__.py`](../cli/b70_cli/__init__.py) | `__version__ = "0.8.0"`. | **Optional manual** | Bump CLI semver (e.g. `0.8.1` or `0.9.0`) if CLI behavior changed since v2.10 (note `15880b67a5` `#788` MiniCPM-o 5.5 companion discovery). |
| [`cli/test_b70.py`](../cli/test_b70.py) | L4978–L4985 hardcode `arcane-v2.10-universal`, `d1c71ad0...`, and `96690255`. | **Manual (CI gate)** | Update assertions to match new `arcane-v2.11-universal` tag, SHA-256, and byte count. |
| [`arcane/tests/test_minicpmo55_cli_catalog_cpu.py`](../arcane/tests/test_minicpmo55_cli_catalog_cpu.py) | L130–L152 hardcode `arcane-v2.10-universal`, `d1c71ad0...`, and release URLs. | **Manual (CI gate)** | Update `B70_RUNTIME_RELEASE` & `ARCANE_ARCHIVE_CAPS` assertions to `arcane-v2.11-universal` (keep `test_engine_dir_sort` testing numerical `v2.10` vs `v2.9` or extend with `v2.11`). |

### 2.3 Benchmark Data, Site Pages & Repo Docs

| File | Current Status on `HEAD` (`4b8800aa47`) | Auto vs Manual | Required Wave 8 Update |
| --- | --- | --- | --- |
| [`data/arcane-live-benchmarks.json`](../data/arcane-live-benchmarks.json) | `version: "v2.10"`, `wave: "Wave-75M4R"`, `commit: "31d3740fdd"`, `154` receipt sources ending at `arcane-v2.10-universal-release-receipts.json`. | **Auto** (`sync_arcane_site_data.py --write`) | Regenerated automatically once `docs/release-notes/arcane-v2.11-universal-release-receipts.json` exists. |
| [`README.md`](../README.md) | `ARCANE_LIVE_DATA` markers (L8, L88, L175) say `v2.10`; **unmarked** links/text at L28 (`Needs v2.10`), L88 (`releases/tag/arcane-v2.10-universal`), L186 (`docs/release-notes/arcane-v2.10-universal.md`), L195 (Balanced KV list omits MiniCPM-o 5.5 `--kv f16` & DeepSeek opt-in `--kv fp4`). | **Hybrid** (markers auto + prose manual) | Run `sync_arcane_site_data.py --write`, then manually update L28, L88 tag URL, L186 release-notes link, and L195 Balanced KV note. |
| [`index.html`](../index.html) | `ARCANE_LIVE_DATA` markers (L569, L680, L2350) say `v2.10` / `Wave-75M4R`; **unmarked** references at L621 (`MiniCPM-o 5.5 ... Needs v2.10`), L1308 (`docs/release-notes/arcane-v2.10-universal-release-receipts.json`). | **Hybrid** (markers auto + HTML manual) | Run `sync_arcane_site_data.py --write`, then manually update L621 (mention HTTP image support + W75M5A–5F speech speedups; keep honest note that MiniCPM-o audio/speech/duplex still use `bin/arcane`) and L1308 receipt link. |
| [`downloads.html`](../downloads.html) | `ARCANE_LIVE_DATA` markers (L204, L347) say `v2.10`; **unmarked** pins at L7/L21/L26 (`<meta>`), L35/L37 (JSON-LD `softwareVersion`/`downloadUrl`), L401–L435 (heading, `dl-badge`, "New in v2.10" blurb, download/tag/checksum/manifest buttons, tarball size/bytes/SHA-256, copy-paste verify box, `b70 pull --engine-only` note), L458 ("New in v2.10" MiniCPM-o callout). | **Hybrid** (markers auto + card/meta manual) | Run `sync_arcane_site_data.py --write`, then manually update `<meta>`, JSON-LD, download card URLs/size/SHA-256/verify snippet, "New in v2.11" highlights, and MiniCPM-o callout. |
| [`minicpm-o.html`](../minicpm-o.html) | **NOT in `sync_arcane_site_data.py`'s `PAGES` list!** Hardcodes `v2.10` in `<meta>`, JSON-LD, eyebrow (L146), engine section (L213), and related links (L401, L404). **Stale Stage-4B speech numbers** at L288–L330 (`675.8 ms` / `27.03 ms/code` / `RTF 0.676` Talker, `101.5 ms` Token2Mel, `129.8 ms` Vocoder, "The talker is next on our list"). **Stale HTTP vision note** at L209 ("We tested pictures there too, but not through the server"). | **Manual (HIGH PRIORITY)** | Update version refs to `v2.11` (and `dateModified`); update RTF chart + speech table to shipped `W75M5D`/`5E`/`5F` numbers (keeping standalone vs integrated live `TTS_UNIT` / `token2wav_ref` strictly separated per `#790`!); update L209 to note HTTP image framing is now wired and live-tested (`W75M5G`), while audio/speech/duplex still use `bin/arcane --serve`; update footer stamp & receipt links. |
| [`own-runtime.html`](../own-runtime.html) | `ARCANE_LIVE_DATA` markers (L145, L340) auto-update; **unmarked** `Arcane v2.10` in `<title>` (L6), `<meta>` (L20, L32), JSON-LD `TechArticle` + `BreadcrumbList` (L37, L40). | **Hybrid** | Run `sync_arcane_site_data.py --write`, then manually bump `<title>`, `<meta>`, and JSON-LD `headline`/`about`/`BreadcrumbList`/`dateModified` to `v2.11`. |
| [`llms.txt`](../llms.txt) | `ARCANE_LIVE_DATA` stamp (L70) auto-updates; **unmarked** current-release bullet at L19 (`Arcane v2.10-universal release notes`, tarball SHA-256, bytes, commit). | **Hybrid** | Run `sync_arcane_site_data.py --write`, demote L19 to `Previous Arcane v2.10-universal release notes`, and insert the new `Arcane v2.11-universal release notes` bullet above it. |
| [`sitemap.xml`](../sitemap.xml) | `<lastmod>2026-12-30</lastmod>` on `/`, `downloads.html`, `minicpm-o.html`, `llms.txt`, `own-runtime.html`, `README.md`. | **Manual** | Bump `<lastmod>` dates on all touched URLs (if release date advances past `2026-12-30`). |
| [`CURRENT.md`](../CURRENT.md) | Tracks latest live/release state. | **Manual** | Record `arcane-v2.11-universal` tag SHA, tarball SHA-256, verification receipts, and next lane. |

---

## 3. Verified Post-v2.10 Commit & Receipt Ledger

All commit SHAs, receipt paths, and metrics below were verified directly against `git log arcane-v2.10-universal..HEAD` (`112` commits; `101` since `c2395be2db`) and tracked files in [`results/`](../results/).

### 3.1 Already Shipped on `main` (Safe to Headline in `arcane-v2.11-universal` Release Notes)

#### A. MiniCPM-o 5.5 Speech Stack (`W75M5A–5F` — Shipped GPU Kernels, All `0/0/0` Spills/Priv/TB)

> **Scope rule (`#790`, commit `a837fbee80`):** Standalone component ABBA latencies (`Talker`, `Token2Mel`, `CausalVocoder`) and integrated live full-omni latencies (`TTS_UNIT`, `token2wav_ref`) are distinct scopes. **Never multiply standalone component speedups** into a fabricated end-to-end multiplier.

| Wave | Commit SHA | Milestone | Verified Standalone ABBA (Card 4 / Card 5 / Card 0, `DIFF=0` Faults) | Verified Integrated Live Full-Omni Metric | Parity & `.ze_info` | Receipt |
| --- | --- | --- | --- | --- | --- | --- |
| `W75M5A` | `8ddde119aa` (+ `a837fbee80` `#790`) | TTS Talker pass 1 (coalesced F16 GEMV + fused QKV/RoPE/KV + GateUpSwiGLU, `263 -> 143` launches/code, `-3.28 MiB`) | `unit_25`: `534.03 -> 41.47 ms` (**`12.88×`**); `step_code`: `19.80 -> 1.53 ms` (`253.33 GB/s`) | Live `TTS_UNIT` 4-run even-$N$ median: **`109.59 ms`** (`24/25` live codes) | Standalone `25/25` exact ref codes; standalone `16` kernels `0/0/0` | [`minicpmo55-stage5a-tts-talker.md`](minicpmo55-stage5a-tts-talker.md) |
| `W75M5B1` | `f4ba3aa307` (+ `a837fbee80` `#790`) | CausalVocoder pass 1 (direct tiled Conv1d, drops `im2col` & `23.43 MiB` `columns_`, `-12.79 MiB` VRAM) | `3.16 s` turn: `122.11 -> 66.76 ms` (**`1.83×`**, `RTF 0.0211`) | Live `token2wav` VRAM `1069 -> 1056 MiB`, `cos_vs_oracle_wav = 0.999999900` | Close FP32 `cos=0.999999999`, `rmse=3.24e-6`; standalone `17` kernels `0/0/0` | [`minicpmo55-stage5b1-vocoder.md`](minicpmo55-stage5b1-vocoder.md) |
| `W75M5B2` | `e471f7176c` (+ `fb8eac77d3` `#790`) | Token2Mel pass 1 (`3pass_8x4` barrier-free register-tiled GEMM, `+0 B` VRAM) | `3.16 s` turn median: `80.51 -> 61.74 ms` (**`1.304×`**, `RTF 0.0195`) | Live `token2wav_ref` `154.12 ms` (`cos=0.999999945`), `TTS_UNIT` median `51.915 ms` | `cos=1.000000000000`, `rmse <= 1.22e-6`; standalone `30` kernels `0/0/0` | [`minicpmo55-stage5b2-token2mel.md`](minicpmo55-stage5b2-token2mel.md) |
| `W75M5C` | `dae4e6b9eb` | CausalVocoder pass 2 (fused `win2_final` + prepacked ConvKernel v2 + fused Snake) | `3.16 s` turn median: `66.90 -> 28.87 ms` (**`2.32×`** vs 5B1, **`4.24×`** vs 4B; `win2` **`3.61×`**) | Live `token2wav_ref`: `154.12 -> 100.22 ms` (**`1.54×` live**); `TTS_UNIT` median `51.805 ms` | `cos=0.999999999079` (identical to 5B1); standalone `36` kernels `0/0/0` | [`minicpmo55-stage5c-vocoder.md`](minicpmo55-stage5c-vocoder.md) |
| `W75M5D` | `91d89e67ec` | TTS Talker pass 2 (fused zero-SLM `SG-RMS` + in-WG `Split-K` GEMV + on-device condition buffer) | `unit_25` median: `40.66 -> 27.63 ms` (**`1.47×`** vs 5A, **`19.33×`** vs 4B, `RTF 0.0276`); `step_code`: **`0.967 ms`** (`400.80 GB/s`) | Live `TTS_UNIT` median: `51.805 ->` **`34.559 ms`** (**`1.50×`** vs 5C, `3.17×` vs 5A; `24/25` live codes) | Standalone `25/25` exact ref codes (`generate_unit` & `generate_unit_from_tokens`); standalone `20` kernels `0/0/0` | [`minicpmo55-stage5d-tts-talker.md`](minicpmo55-stage5d-tts-talker.md) |
| `W75M5E` | `15c4a97495` | Token2Mel pass 2 (3-pass scaled-FP16 `×2048` XMX DPAS + `KS=16 SplitKFA`, `+0 B` weight VRAM) | `3.16 s` turn median: `61.83 -> 34.01 ms` (**`1.82×`** vs 5B2, **`2.98×`** vs 4B, `RTF 0.0108`) | Live `token2wav_ref`: `100.79 ->` **`73.343 ms`** (**`1.37×` live**, `43.1×` real-time, `cos=0.9999999495`) | `cos >= 0.99999999999997`, `rmse <= 1.66e-6`; standalone `41` kernels `0/0/0` | [`minicpmo55-stage5e-token2mel.md`](minicpmo55-stage5e-token2mel.md) |
| `W75M5F` | `dfe0b2a829` | CausalVocoder pass 3 (3-pass scaled-FP16 `×2048` XMX `Conv1d`, 64B base + 16B pitch alignment, `+0 B` weight VRAM) | `3.16 s` turn median: `28.46 -> 14.97 ms` (**`1.90×`** vs 5C, **`8.16×`** vs 4B, `RTF 0.00474` = **`211×` real-time**) | Live `token2wav_ref`: `73.343 ->` **`62.796 ms`** (**`1.17×` live**, `RTF 0.0199` = **`50.3×` real-time**, `cos=0.9999999493`) | `cos=0.999999999113`, `rmse=3.159e-6`; standalone `21` kernels `0/0/0`; full binary `74` images / `6,522` kernels `6/19/31 (+0/+0/+0)` | [`minicpmo55-stage5f-vocoder.md`](minicpmo55-stage5f-vocoder.md) |

- Supporting MiniCPM-o 5.5 receipts post-v2.10: `0fe6859935` (Stage 4A `#785` audio/omni cosine causal isolation, [`minicpmo55-stage4a-785-cosine-isolation-turind8.md`](minicpmo55-stage4a-785-cosine-isolation-turind8.md)), `1bfb9da1dc` (`#776` DSpark intake screen, [`minicpmo55-776-dspark-intake-turind8.md`](minicpmo55-776-dspark-intake-turind8.md)), and `15880b67a5` (`#788` CLI companion discovery fix).

#### B. Core GPU Kernels, Quantization, Long Context & Serving Contracts

| Area / Issue | Commit SHA(s) | Verified Headline Metric / Contract | Verified Receipt(s) |
| --- | --- | --- | --- |
| **`#580` Qwen3.5 DPAS256 direct FP16 KV decode** (+ non-Lossless HD=256 ESIMD SLM) | `737aae0f43` (+ `03853f83b1`, `8399dbe90e`) | **Qwen3.5-9B** (Balanced, FP16 KV, B70): **`+78.6%`** (`1.7855×` vs V0: `23.633 -> 42.195 tok/s`, `42.31 -> 23.70 ms/tok`) and **`+16.3%`** (`1.163×` vs E7: `36.283 -> 42.195 tok/s`) at **`P=131,072`**; **`1.4555×`** vs V0 / `1.0969×` vs E7 at `P=65,536` (`33.941 -> 49.401 tok/s`); **`100%` exact token parity** across all 5 depths (`4861..131072`). Lossless & SWA unconditionally excluded; rollback `B70_GQA_SPLITK_DPAS=0`; zero new spills (`19/17/42` unchanged on build). Prior commit `03853f83b1` also sealed all 3 MoE XMX paths in Lossless/verify + Split-K NaN propagation. | [`attn-580-direct-f16-dpas-decode-screen.md`](attn-580-direct-f16-dpas-decode-screen.md) · [`attn-580-stage2-steve-b70s.json`](attn-580-stage2-steve-b70s.json) |
| **`#715` LFM2.5-24B Q8P-MoE DPAS prefill fix** *(license: `lfm1.0` personal research/eval only)* | `adb45443e8` | **`4.28×`** (`4.2796×`) Balanced prefill recovery vs `Q8P_MOE_DPAS=0` rollback (`726.45 -> 3,108.90 tok/s`, `P=2048`, `--kv f16`). Shipped default (`3,128.90 tok/s` prefill / `132.06 tok/s` decode) beats raw `B70_MOE_XMX=1` (`2,981.10` / `122.33 tok/s`) by `1.0496×` prefill and `1.0796×` decode with identical 64-token SHA-256 (`445c2d13...`); Lossless strict oracle `2.486×` prefill / `1.0794×` decode with golden SHA-256 match; `DIFF=0` faults. | [`lfm25-715-prefill-dpas-fix-steve-b70s.md`](lfm25-715-prefill-dpas-fix-steve-b70s.md) · [`lfm25-715-prefill-dpas-fix-steve-b70s.json`](lfm25-715-prefill-dpas-fix-steve-b70s.json) |
| **`#793` Multi-slot sampling HTTP 400 contract** (DeepSeek-V4.1 & Muse + Win11 regression) | `262f1e740c` (fix), `5c56dc25bf` (6× B70 live), `a4efd6a030` (Win11 live) | Honest `/health` `client_capabilities.sampling=false` when `--slots > 1` without `wide_sampling=1`; **`24/24` PASS** HTTP `400` (`application/json`, zero engine commands, `0` worker resets) across OpenAI/Ollama/Anthropic streaming & non-streaming on 6× B70 DeepSeek-V4.1 `--slots 8`; `4/4` concurrent greedy burst survivors + warm-vs-warm bit-exact parity + `--slots 1` deterministic seeded sampling control; Win11 Xe-LPG Gemma-4 E4B regression `PASS` (`0` resets, `0` faults). | [`deepseek41-793-multislot-4xx-live-turind8.md`](deepseek41-793-multislot-4xx-live-turind8.md) · [`windows-xelpg-793-serving-regression-ai5090.md`](windows-xelpg-793-serving-regression-ai5090.md) |
| **`#668` DeepSeek-V4.1-Flash populated 1,000,000-token `--kv fp4` proof** | `e0903bee24`, `15034bb8df`, `8d59cdc667`, `e0dce4515a` | **Paired 1,000,000 populated tokens** on `6× B70 EP6` (`--ctx 1048576 --spec 0 --mode balanced`): **`f16 == fp4` bit-exact `8/8` tokens** retrieving held-out needle `POLARIS-8841-Z5` (`sha=5c9e36d53bf9...`, `DIFF=0` faults). `--kv fp4` saves **`-4.06 GiB`** total VRAM (`164.29 -> 160.23 GiB`, `+0.902 GiB` on tightest rank `r5`), runs **`+12.39%`** faster 1M decode (`14.69 -> 16.51 tok/s`, `-3.49%` prefill `2,304.31 -> 2,223.90 tok/s`), and matches `128/128` tokens bit-exact at `64K G128 --spec 5` (`107.07 -> 109.59 tok/s`). `--kv f16` stays default and mandatory in Lossless (`--kv fp4` opt-in for Balanced/Speed). | [`deepseek41-wave31-fp4-1m-668-turind8.md`](deepseek41-wave31-fp4-1m-668-turind8.md) · [`deepseek41-wave31-fp4-1m-parity-cap-turind8.md`](deepseek41-wave31-fp4-1m-parity-cap-turind8.md) · [`deepseek41-wave31-fp4-668-v2-turind8.md`](deepseek41-wave31-fp4-668-v2-turind8.md) |
| **`#680` / `#742` / `#568` Windows 11 Xe-LPG & Linux PCI-card milestones** | `95f525ccf7` (`#680` Win11), `1bfb9da1dc` (`#680` Linux), `a3fc03ee85` (`#742` + `#568` Win11) | **`#680` `--pci-cards`:** `4/4` positive matches (`LFM2-VL-1.6B` & `Gemma-4-E4B`) + `2/2` greedy SHA-256 parity + `9/9` fail-closed `rc=2` negative CLI checks on Win11 Xe-LPG (`0000:00:02.0`), plus live TurinD8 Linux multi-card ordering. **`#742` `B70_PREFILL_CHUNK`:** `5/5` chunk sizes (`32..512`) 100% bit-exact (`P=2049`, Lossless); `chunk=32` cuts wire cancel p50 **`12.6×`** (`2,722.95 -> 216.78 ms`) & HTTP abort->200 **`6.3×`** (`7,408.15 -> 1,166.77 ms`) at `+4.45%` prefill cost, `0` resets. **`#568` `--prefill-stall-timeout`:** healthy `38.88 s` cold `P=2049` survives `--stall-timeout 2.0`; forced `0.5 s` timeout trips cleanly in `1,073.68 ms` with HTTP `502`, `0` orphans, fail-closed `503`, and clean restart recovery. | [`pci-cards-680-windows-xelpg-ai5090.md`](pci-cards-680-windows-xelpg-ai5090.md) · [`pci-cards-680-live-turind8.md`](pci-cards-680-live-turind8.md) · [`windows-xelpg-742-prefill-chunk-ai5090.md`](windows-xelpg-742-prefill-chunk-ai5090.md) · [`windows-xelpg-568-prefill-timeout-ai5090.md`](windows-xelpg-568-prefill-timeout-ai5090.md) |
| **Wave CR Win32 x64 SHA-NI enablement & live Xe-LPG vision/SHM qual** | `33b19c8716` | Enabled `B70_PCKPT_SHA_NI` on Windows x64 (`_M_X64` in `dense_prefix_ckpt.hpp`), fixing silent scalar SHA-256 fallback under MSVC/`icx`. Live Win32 SHM ingress p50 speedup vs before-fix: **`7.36×`** @ `448×448` (`2.090 -> 0.284 ms`), **`4.46×`** @ `896×672` (`5.488 -> 1.231 ms`), **`4.71×`** @ `1920×1080` (`17.916 -> 3.803 ms`) — and **`2.67×–13.63×`** faster than legacy disk tempfiles with `0` tempfiles created; plus live `LFM2-VL-1.6B` & `Gemma-4-12B` Xe-LPG direct-pipe & HTTP qualification (`0` faults). | [`xelpg-vision-shm-shani-live-ai5090.md`](xelpg-vision-shm-shani-live-ai5090.md) · [`xelpg-vision-shm-shani-live-ai5090.json`](xelpg-vision-shm-shani-live-ai5090.json) |
| **`#795` / `#796` / `#784` & `W75M5G/I/M` Vision/Omni Server & Host Plumbing** | `2e8329a4c9`, `6aafa80fab`, `2c262c9048`, `a28a597cca`, `f9f4ab12e9`, `a3b0e9f797`, `c338ccb042`, `5b5adce71d`, `c58aaaa829`, `fb747d3b24`, `2cf9c3b237`, `e8df4e0da6`, `124f18e958`, `b232d5901e`, `4b8800aa47` | **Shipped host/server/C++ plumbing & baselines:** MiniCPM-o 5.5 HTTP `<image>/<slice>` framing + auto Balanced `--kv f16` + fail-closed `max_slice_nums` (bit-for-bit HTTP vs Stage 4A Direct Pipe parity in [`minicpmo55-w75m5g-baseline-turind8.md`](minicpmo55-w75m5g-baseline-turind8.md)); bounded SHM RGB ring (`vision_shm_ring.py` + `vision_shm_ring_consumer.hpp` `SR`/`IS` + cross-lang tests); C++20 exact lossless temporal slice cache (`minicpmo_slice_cache.hpp`) + deterministic `vision_fixtures.py`; `#784` realtime playout cutoff & late-truncate ordering (`2cf9c3b237`); `#796` honest realtime video capability & `W75M5M-Server` real `EngineWorker`-backed `OmniVideoCallbacks` + multi-replica picture-ID ownership & reset-epoch seal (`e8df4e0da6`, `b232d5901e`); `#795` `bench_vision.py` 4-way FPS / tri-state `cached` / `--shm` / `cap1` / `shm_publish_ms` seal (`fb747d3b24`, `124f18e958`, `4b8800aa47`); locked Wave 1 OCR/duplex (`5b5adce71d`) and Wave 7 8-frame 1080p screen-share (`c58aaaa829`) baselines. | [`minicpmo55-w75m5g-baseline-turind8.md`](minicpmo55-w75m5g-baseline-turind8.md) · [`minicpmo55-w75m5g-ocr-duplex-gate-turind8.md`](minicpmo55-w75m5g-ocr-duplex-gate-turind8.md) · [`minicpmo55-w75m5m-screenshare-baseline-turind8.md`](minicpmo55-w75m5m-screenshare-baseline-turind8.md) |
| **Other shipped reliability/CI hardening** | `15880b67a5` (`#788`, `#660`), `9d7f22c307` (`#541`), `2a9de9a233` / `1d416d4677` (`#590`, `#686`, `#682`), `4708b53600` (`#789`), `6c5322baf2` (`#644`) | MiniCPM-o 5.5 CLI companion discovery (`#788`); opt-in bounded `HostPrefixCache` disk tier (`#660`); Qwen4 tool-stream SSE & abort-drain isolation (`#541`); Qwen4 W39+W42 live GPU pass & opt-in `B70_MUSE_DFLASH_FULL_FORWARD` (`#590`, `#686`, `#682`); IKC AMD SGPR+VGPR coverage gate (`#789`); DeepSeek-V4.1 `#644` Wave-28B dispatch proof & P2K/P4K/P8K DSpark yield. | [`serve-541-tool-stream-and-abort-isolation.md`](serve-541-tool-stream-and-abort-isolation.md) · [`deepseek41-644-dspark-yield-turind8.md`](deepseek41-644-dspark-yield-turind8.md) |

### 3.2 Upcoming / In-Flight Vision Sprint Items (`W75M5J` / `W75M5K` / `W75M5L` — DO NOT Claim as Shipped GPU Speedups in v2.11!)

| Track | Commit SHA(s) on `HEAD` | Current Status on `main` | Honesty Rule for `v2.11` Release Notes |
| --- | --- | --- | --- |
| **`W75M5J`** (ViT FP16 FTZ `LO_SCALE=2048`, load-time VNNI prepack, fused `gelu_tanh` epilogue) | `124f18e958` (+ `4b8800aa47` wording sync) | **Read-only audit + CPU golden oracle ONLY** ([`minicpmo55-w75m5j-ftz-prepack-audit.md`](minicpmo55-w75m5j-ftz-prepack-audit.md), `arcane/tests/test_minicpmo_vit_w75m5j_oracle_cpu.cpp`). Zero ViT GPU kernel edits yet. | **Do NOT claim ViT GPU speedup or FTZ fix as shipped** unless W75M5J GPU kernels land & pass BMG-G31 ABBA before tagging v2.11. |
| **`W75M5K`** (Thinker visual prefill bucketized MoE plan reuse) | `4b8800aa47` | **Read-only audit + CPU MoE plan oracle ONLY** ([`minicpmo55-w75m5k-thinker-prefill-audit.md`](minicpmo55-w75m5k-thinker-prefill-audit.md), `arcane/tests/test_minicpmo_w75m5k_moe_plan_cpu.cpp`). Zero Thinker GPU kernel edits yet. | **Do NOT claim Thinker visual prefill GPU speedup as shipped** unless W75M5K GPU kernels land & pass BMG-G31 ABBA before tagging v2.11. |
| **`W75M5L`** (VRAM Duplex `SNAP`/`REWIND` GPU optimization) | Before-anchor only (`5b5adce71d`) | **Blueprint in-flight; no GPU implementation on `main` yet.** Only the host-RAM before-anchor (`62.812 MiB` snapshot, `~22.0–22.4 ms` SNAP, `~3.1 ms` warm REWIND, 100% bit-exact) is locked in [`minicpmo55-w75m5g-ocr-duplex-gate-turind8.md`](minicpmo55-w75m5g-ocr-duplex-gate-turind8.md). | Keep `SNAP`/`REWIND` described honestly as host-RAM (`62.8125 MiB`) until `W75M5L` ships. |
| **Live Linux BMG-G31 `W75M5G-B1` / `W75M5I-Host` / `W75M5M-Host` rebuild** | Source landed in `a28a597cca`, `f9f4ab12e9`, `a3b0e9f797` | Source is on `main` and CPU-tested, and `minicpmo55-w75m5g-baseline-turind8.md` / `screenshare-baseline-turind8.md` ran on the pre-CN post-W75M5F binary (`19b0c3d9...`). | Rebuilding `bin/arcane` for v2.11 automatically includes `W75M5G-B1`/`W75M5I-Host`/`W75M5M-Host`; capture live Card smoke + SHM `@@CAP shm_ring=1 max_slice_nums=1` on the actual v2.11 binary before publishing! |

---

## 4. Exact Wave 8 Validator Command Sequence & Current `HEAD` (`4b8800aa47`) Baseline

### 4.1 Baseline Status Recorded Read-Only on `HEAD` (`4b8800aa47`)

| Validator Command | Current Status on `HEAD` | Exact Observed Output |
| --- | :---: | --- |
| `python3 -B tools/sync_arcane_site_data.py --check` | **PASS (`RC=0`)** | `OK: v2.10 Wave-75M4R · 154 receipts` |
| `python3 -B tools/check_site_freshness.py --strict` | **PASS (`RC=0`)** | `OK: Arcane v2.10 Wave-75M4R · 0 warnings` |
| `python3 -B tools/check_site_theme.py` | **PASS (`RC=0`)** | `check_site_theme: OK (80 pages verified against site.css, WCAG AA >= 4.5:1)` |
| `python3 tools/stage-pages.py --dry-run --max-bytes 900000000` | **PASS (`RC=0`)** | `Pages plan: 8281 files, 718183574 bytes; 0 errors, 1997 historical/directory-link warnings` (`79.8%` of `900 MB` cap) |
| `python3 -B tools/check-repository-hygiene.py --base HEAD` | **PASS (`RC=0`)** | `checked 252525 tracked paths, 0 changed; 0 large-artifact warnings, 0 errors` |
| `python3 tools/validate-claims.py` | **PASS (`RC=0`)** | `OK: 12 claims valid` |
| `python3 -B tools/check-pinned-hashes.py --historical-manifest audits/repository-cleanup/2026-10-10/pin-audit.json` | **PASS (`RC=0`)** | `checked 318 literal file pins: 87 match, 231 drifted, 0 target absent` (`230 recoverable, 1 explicitly blocked; 5 maintained verifier identities match`) |
| `python3 tools/check-doc-links.py README.md index.html downloads.html minicpm-o.html own-runtime.html docs/release-notes/arcane-v2.10-universal.md` | **PASS (`RC=0`)** | `checked 6 documents, 0 new broken repository-relative link(s) in 0 file(s), 0 known-broken` |
| `python3 -B -m unittest tools/test_stage_pages.py` | **PASS (`RC=0`)** | `Ran 22 tests ... OK` |
| `python3 -B -m unittest tools/test_repository_hygiene.py` | **PASS (`RC=0`)** | `Ran 17 tests ... OK` |
| `python3 -B -m unittest tools/test_arcane_site_freshness.py` | **PASS (`RC=0`)** | `Ran 33 tests ... OK` |
| `python3 -B -m unittest tools/test_check_site_theme.py` | **PASS (`RC=0`)** | `Ran 3 tests ... OK` |
| `python3 -B -m unittest arcane/tests/test_minicpmo55_cli_catalog_cpu.py` | **PASS (`RC=0`)** | `Ran 17 tests ... OK` |
| `python3 tools/check-doc-links.py` *(unscoped default 649 docs)* | **PRE-EXISTING FAIL (`RC=1`)** | `446 new broken repository-relative link(s) in 19 file(s)` (all historical links to archived `experiments/own-xpu-runtime/...`) |
| `python3 tools/check-doc-links.py --all-tracked --baseline audits/repository-cleanup/2026-10-10/link-baseline.json` | **PRE-EXISTING FAIL (`RC=1`)** | `3238 new broken repository-relative link(s) in 727 file(s), 523 invalid baseline evidence binding(s)` (pre-existing post-migration drift) |
| `python3 tools/validate-repro-guides.py` | **PRE-EXISTING FAIL (`RC=1`)** | `1 error`: `repro/qwen38-flash-next-iq3xxs-ownrt-tp1-b70/README.md` -> missing `experiments/own-xpu-runtime/stage2/packet165-warm-prefill` |
| `python3 -B -m unittest tools/test_check_doc_links.py` *(Windows host)* | **HOST-SPECIFIC FAIL (`RC=1`)** | `2/21` failures on Windows (`\\?\` symlink target handling in `os.readlink`); run on Linux CI runner |

### 4.2 Copy-Pasteable Wave 8 Release-Cut Validation Sequence (Linux Build/Release Host)

Run in this exact order during Wave 8:

```bash
# Phase 1 — Packaging & Tag Provenance (after updating make-release.sh + rebuilding bin/arcane)
bash -n arcane/scripts/make-release.sh
bash -n scripts/make-b70-runtime-release.sh
python3 -B -m unittest -v arcane/tests/test_make_release_packs_613.py arcane/tests/test_make_release_voice_residency_cpu.py

# Create annotated tag on exact packaged commit BEFORE final packaging check (#731)
COMMIT_FULL="$(git rev-parse --verify HEAD)"
git tag -a -m "Arcane arcane-v2.11-universal release" arcane-v2.11-universal "$COMMIT_FULL"
git rev-parse --verify "arcane-v2.11-universal^{commit}"   # MUST equal $COMMIT_FULL

ARCANE_CHECK_TAG=arcane-v2.11-universal bash arcane/scripts/make-release.sh \
  --version v2.11-universal --gpu-target bmg_g31 --engine-bin /path/to/b70_engine --out-dir /tmp/arcane-v2.11-dist

# Push tag + upload tarball, manifest.json, SHA256SUMS.txt to GitHub Release, then verify API deref (#731):
# gh api repos/steveseguin/b70-optimization-lab/commits/arcane-v2.11-universal --jq .sha  # MUST equal $COMMIT_FULL

# Phase 2 — Sync site data & update CLI + HTML + release notes + receipts JSON
python3 -B tools/sync_arcane_site_data.py --write
python3 -B tools/sync_arcane_site_data.py --check
python3 -B tools/check_site_freshness.py --strict
python3 -B tools/check_site_theme.py

# Phase 3 — Targeted doc-link check on EVERY touched/new doc & site page (must be 0 broken)
python3 tools/check-doc-links.py \
  README.md index.html downloads.html minicpm-o.html own-runtime.html \
  docs/release-notes/arcane-v2.11-universal.md

# Phase 4 — Pages dry-run budget check (must stay well under 900,000,000 bytes with 0 errors)
python3 tools/stage-pages.py --dry-run --max-bytes 900000000

# Phase 5 — Unit tests, CLI tests & repository hygiene before committing
python3 -B -m unittest -v \
  tools/test_stage_pages.py \
  tools/test_repository_hygiene.py \
  tools/test_arcane_site_freshness.py \
  tools/test_check_site_theme.py \
  tools/test_check_doc_links.py \
  arcane/tests/test_minicpmo55_cli_catalog_cpu.py
(cd cli && python3 -B -m unittest -v test_b70.TestArcaneV21Catalog test_b70_installer test_b70_local_engine test_issue301_runtime_caps)
python3 -B tools/check-repository-hygiene.py --base HEAD
```

---

## 5. Pre-Existing Stale Numbers & Release-Cut Pitfalls to Watch Out For

1. **BLOCKER — `make-release.sh` omits two new `arcane/serve/` runtime modules (`vision_shm_ring.py`, `omni_vision_policy.py`):**
   - Added in Wave CL (`2c262c9048`) and imported by `universal_server.py` (L90–L109, L4344–L4346, L6235) and `realtime_bridge.py` (L572–L575).
   - Currently `make-release.sh` (L242) and `scripts/make-b70-runtime-release.sh` (L249) only bundle `host_ram.py`, `residency.py`, `ws_stdlib.py`, `realtime_bridge.py`. Shipping v2.11 without bundling both new modules will cause `universal_server.py:4346` to raise `RuntimeError("omni_vision_policy module is unavailable")` for MiniCPM-o 5.5 realtime video and silently disable SHM vision ring ingress (`vision_shm_ring=None`).
   - Also update `make-release.sh` `manifest.json` (`gguf_architectures` is missing `"nemochonk"`) and `arcane/tests/test_make_release_voice_residency_cpu.py`.
2. **`minicpm-o.html` is invisible to `check_site_freshness.py` and holds stale Stage-4B numbers:**
   - `sync_arcane_site_data.py` only inspects `PAGES = ("index.html", "downloads.html", "own-runtime.html", "README.md", "llms.txt")`.
   - `minicpm-o.html` still displays `v2.10` (~10 places), pre-optimization Stage-4B speech numbers (`675.8 ms` / `27.03 ms/code` Talker, `101.5 ms` Token2Mel, `129.8 ms` Vocoder), and the outdated sentence `"We tested pictures there too, but not through the server."` (HTTP `<image>/<slice>` framing is now wired and live-verified in `W75M5G`).
3. **Hardcoded `v2.10` SHA-256 assertions in TWO CI test suites:**
   - Both [`cli/test_b70.py`](../cli/test_b70.py) (L4978–L4985) and [`arcane/tests/test_minicpmo55_cli_catalog_cpu.py`](../arcane/tests/test_minicpmo55_cli_catalog_cpu.py) (L130–L152) hardcode `"arcane-v2.10-universal"`, `96690255`, and `d1c71ad0...`.
   - Updating `cli/b70_cli/catalog.py` without updating both tests will fail `repository-hygiene.yml`. Keep all older `ARCANE_ARCHIVE_CAPS` entries intact and **append** the new `arcane-v2.11-universal` key.
4. **Release publication ordering (avoid `b70 pull --engine-only` 404 window & `#731` tag drift):**
   - Upload `arcane-v2.11-universal-bmg_g31-ubuntu2404-x86_64.tar.gz`, `manifest.json`, and `SHA256SUMS.txt` to the GitHub Release for annotated tag `arcane-v2.11-universal` **before** pushing the commit that updates `cli/b70_cli/catalog.py` (which `scripts/install-b70.sh` fetches live from `main`).
   - Always pass `ARCANE_CHECK_TAG=arcane-v2.11-universal` to `make-release.sh` and verify `git rev-parse --verify "arcane-v2.11-universal^{commit}"` matches the packaged `COMMIT_FULL` (`#731`). Remember that in v2.10, tag `31d3740fdd` preceded the docs/site commit `c2395be2db` by 11 commits — expect a clean 2-step sequence (Step 1: engine/packaging bump + annotated tag + tarball upload; Step 2: release notes + receipts JSON + CLI catalog + site refresh commit).
5. **Unmarked HTML/Markdown references outside `ARCANE_LIVE_DATA` blocks:**
   - `sync_arcane_site_data.py --write` only updates `ARCANE_LIVE_DATA` blocks and `data/arcane-live-benchmarks.json`. It will **not** update `<title>`, `<meta>`, JSON-LD (`downloads.html`, `own-runtime.html`, `minicpm-o.html`), `index.html:1308` receipt href, `downloads.html` tarball card/SHA-256 snippet, `README.md:88,186,195`, or `llms.txt:19`. Running `python3 -B tools/check_site_freshness.py --strict` catches prose version mismatches across the 5 managed pages (not `minicpm-o.html`).
6. **GitHub Pages 900 MB staging cap (`stage-pages.py`):**
   - Current staged size is **`718,183,574` bytes (`718.18 MB`, `8,281` files) = `79.8%`** of the `900,000,000`-byte limit in [`.github/workflows/pages.yml`](../.github/workflows/pages.yml) (`~181.8 MB` headroom). Avoid linking huge multi-MB raw JSON files via repo-relative paths from HTML pages when a GitHub `blob/main` URL suffices, and verify with `stage-pages.py --dry-run --max-bytes 900000000`.
7. **Pre-existing whole-repo doc-link & repro-guide failures (do not confuse with v2.11 regressions):**
   - Unscoped `tools/check-doc-links.py` (`446` broken in `19` historical files), `--all-tracked --baseline` (`3,238` broken, `523` invalid baseline bindings), and `tools/validate-repro-guides.py` (`1` missing archived `experiments/own-xpu-runtime/...` dependency) already fail on `HEAD` due to earlier archival of `experiments/own-xpu-runtime/`. Gate v2.11 cleanly using targeted `tools/check-doc-links.py <touched-files...>` plus `tools/check-repository-hygiene.py --base HEAD`.
8. **`#790` / `#795` / `lfm1.0` honesty guardrails:**
   - Never multiply MiniCPM-o 5.5 standalone component speedups (`19.33×` Talker, `2.98×` Token2Mel, `8.16×` Vocoder); always cite live `TTS_UNIT` (`34.56 ms`) and `token2wav_ref` (`62.80 ms`, `50.3×` real-time) separately.
   - Keep `vit_gpu_fps`, `image_encode_fps`, `raw_frame_e2e_fps`, and `committed_turn_fps` distinct (`#795`).
   - Keep `W75M5J`, `W75M5K`, and `W75M5L` clearly marked as upcoming/read-only blueprints unless GPU implementations land and pass live BMG-G31 ABBA before tagging.
   - Label `LFM2.5` as `lfm1.0` (personal research/eval only) and DeepSeek-V4.1 `--kv fp4` as opt-in for Balanced/Speed (`--kv f16` remains default & mandatory in Lossless).
