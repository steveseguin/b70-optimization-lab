# Arcane — Private AI on Intel Arc Graphics

**Arcane** runs fast, private, free AI models on your own Intel Arc graphics card — chat, read screenshots, talk with live 1080p video and voice, and generate video with sound. Use the clickable **[Arcane Desktop](https://github.com/steveseguin/arcane-desktop)** app, **one single portable Windows 11 ZIP** (no Python install needed), or the two-command **[`b70` CLI](cli/README.md)**.

Latest published release: **<!-- ARCANE_LIVE_DATA:START version -->v2.11<!-- ARCANE_LIVE_DATA:END -->** · Preparing **v2.12** ([draft notes](docs/release-notes/arcane-v2.12-universal-release-notes.md)) — faster exact mode when several chats run at once, one simple Windows download (coming in v2.12), built-in photo support, and a new Apache-2.0 coding model (`Devstral Small 2 24B`).

## 10-second check: can my computer run this?

**On Windows:** press **Ctrl + Shift + Esc** → **Performance** → **GPU** and read the card name. *(On Linux, check your graphics card in System Info or run `lspci | grep -i vga`.)* [Try the 10-second interactive PC checker →](https://neural.download/can-my-pc-run-this.html)

| Your graphics card | Status | What to expect |
| --- | --- | --- |
| **Intel Arc Pro B70 (32 GB)** | **Verified (Linux + Win11)** | Full speed for chat, images, live 1080p video/voice, and multi-card rigs. |
| **Intel Arc B580 (12 GB), Pro B50 (16 GB), Pro B60 (24 GB), B65 Super (32 GB)** | **N/A — awaiting real card tests** | Build files are included; no verified speed numbers yet. [Help run the 5-min test →](https://neural.download/learn/intel-b580-b50-b60-testing.html) |
| **Regular Intel laptop graphics (built-in)** | **Experimental only** | Can load small starter tests on Windows; big models run slowly. |
| **NVIDIA, AMD, or Mac** | **Not standalone yet** | Standalone Arcane targets Intel Arc today. *Two-card preview:* experimental Windows **Intel B70 + AMD RX 9060 XT** split beats solo B70 ([details](#hybrid-intel-b70--amd-rx-9060-xt-preview-win11)). |

### How fast will it feel?

A typical person reads about **4 words per second**. All speeds below are measured on **1× Intel Arc Pro B70 (32 GB)** with **Exact (Lossless)** (default, safest) and **Balanced** (faster) labeled separately:

- **Everyday chat + screenshots (`Ajax-9B` with personality add-on, Linux):** **`~45 words/sec`** (Exact mode) — a full paragraph every 2 seconds, plus instant screenshot reading.
- **Fast big chat (`Agent-Venus-35BA3B` & `Agnes-3.1-Flash`, Windows 11):** **`~115–150 words/sec`** (Exact mode) — plus a compact Linux version of `Agent-Venus` at **`~88 words/sec`** (Exact mode).
- **Apache-2.0 coding model (`Devstral Small 2 24B`, Linux):** **`~22 words/sec`** (Exact & Balanced modes) — over 5× faster than reading speed.
- **Live 1080p screen + voice (`MiniCPM-o 5.5`, Linux):** **`~5 fresh 1080p frames/sec`** in **Balanced** mode (`5.12 FPS` OCR; `5.10 FPS` photo) or **`~2.7 fresh frames/sec`** in **Lossless** exact mode (`2.72 FPS`).

*Default is **Lossless** (exact answers). Whenever **Balanced** (faster, slightly relaxed math) is shown, it is labeled separately — never mixed.*

## Start in 3 simple steps

1. **Get Arcane (choose one):**
   - **Desktop app (easiest):** Open **[Arcane Desktop](https://github.com/steveseguin/arcane-desktop)** and pick a starter model.
   - **One portable Windows 11 ZIP (coming in v2.12):** Unzip a single file and start — no Python install and no extra download needed. Photos and screenshots work right away. See the [Windows 11 guide](https://neural.download/learn/windows-quickstart-ui.html).
   - **Linux (Ubuntu 24.04):** Run the one-line installer in the [detailed quickstart](#60-second-quickstart).
2. **Download and chat (zero extra flags):**
   ```bash
   b70 pull ajax-9b && b70 run ajax-9b
   ```
   Arcane downloads `Ajax-9B` and automatically attaches its personality add-on. Add `--vision` to `b70 pull ajax-9b` if you also want image chat. *(On Windows PowerShell 5.1, run `.\b70-cli.cmd pull ajax-9b` and `.\b70-cli.cmd run ajax-9b` on two separate lines.)*
3. **Open the control console or connect your favorite apps:**
   ```bash
   b70 serve ajax-9b --port 8001
   ```
   Open **[http://127.0.0.1:8001/ui](http://127.0.0.1:8001/ui)** — Arcane’s **Oversight & Management Console** (GPUs, memory, active model, health checks, and one-click setup files for coding tools, chat apps, and streaming tools). Use **Arcane Desktop** for daily chatting.

### 6 illustrated beginner-to-pro guides

- **[Start Running AI on Windows 11](https://neural.download/learn/windows-quickstart-ui.html)** — unified portable ZIP, health check, and first chat
- **[Run Ajax-9B on Your Windows PC](https://neural.download/learn/windows-ajax-9b-odysseus.html)** — PewDiePie’s `Ajax-9B` zero-flag setup & Odysseus tool use
- **[Try MiniCPM-o 5.5 on One Arc Pro B70](https://neural.download/learn/minicpm-o-55-omni.html)** — live 1080p vision, speech in/out & Balanced vs Lossless FPS
- **[Connect Your Favorite Apps to Arcane](https://neural.download/learn/connect-agents-and-ssn.html)** — OpenAI/Ollama/Anthropic endpoints, coding agents & Social Stream Ninja
- **[Use Two Graphics Cards — or Share Your Home PC](https://neural.download/learn/hybrid-multi-gpu-p2p.html)** — encrypted laptop-to-PC sharing & `B70 + RX 9060 XT` preview
- **[Help Test Intel Arc B580, Pro B50 & Pro B60](https://neural.download/learn/intel-b580-b50-b60-testing.html)** — 5-minute test kit (no personal info collected)

| I want to… | Start here |
| --- | --- |
| See if my model runs | [Supported models](#supported-models) · [Should work, not tested yet](#should-work-not-tested-yet) · [Model catalog](https://neural.download/models/) |
| Try a model step by step | [Detailed quickstart](#60-second-quickstart) · [Command guide](cli/README.md) · [FAQ](docs/faq.md) |
| Check what landed since v2.11 | [Highlights on `main` (`52387b09fc`)](#highlights-on-main-preparing-v212) |
| Connect an app or coding agent | [API examples](#try-the-apis) · [Open WebUI & exporters](#connect-open-webui--coding-agents) · [Media inputs](#multimodal-inputs) |
| Make a video with sound | [Video with sound](#video-with-sound) |
| Compare speeds honestly | [Benchmarks](#intel-arc-pro-b70-benchmarks) · [Quality modes](#choose-a-quality-mode) |
| Adopt or test **IKC v2** | [IKC v2 hub](https://neural.download/ikc/) · [Walkthrough](https://neural.download/ikc/walkthrough.html) |
| Work on the engine | [Directory map](DIRECTORY_MAP.md) · [How it works](#how-arcane-uses-xe2) · [Build](arcane/README.md#from-this-checkout) · [Contribute](CONTRIBUTING.md) |

## Highlights on `main` (preparing v2.12)

Everything below is in `main` at **`52387b09fc`** (plus upstream Wave 8–9 audit notes at `ed917334e2` / `5a407f85f0` where labeled, Jan 2, 2027) while **v2.11** remains the most recent published GitHub release tag ([draft `v2.12` notes](docs/release-notes/arcane-v2.12-universal-release-notes.md)). `R13` bare-`PATH` Win11 launch is verified (Dell T2 `R13-G31`: `72/72` `I7 v1.1` Grand Slam, `0` `WHEA 17` across `3h25m`); final unified `v2.12` Win11 ZIPs are pending publication before `v2.12` is tagged.

<details>
<summary><strong>Detailed Wave S3, 6B, 7 &amp; upstream Wave 8–9 / R11–R13 receipts (expand)</strong></summary>

- **Wave S3 (`52387b09fc`) — Live `H1` WC Ring cross-vendor handoffs & `I3` on 4 live GPU paths (`q8_0-planar@1`):** OpenCL PAL `CL_MEM_ALLOC_HOST_PTR` cuts `M=1` B70 → RX 9060 XT synthetic hops to **`17.3 µs` p50** (`d=2048`, `2.7×–3.9×` vs cited earlier `46–67 µs` baseline) and **`25.9 µs` p50** (`d=8192`, `1.8×–2.6×` vs baseline); GPU-`Q8_0` rescues the **AMD OpenCL PAL cliff between `64` and `68 KiB`** (`60.0 → 159.3 µs`) by **`4.28×`** at `M=12, d=4096` (`253.8 → 59.3 µs/hop` pipelined). On `M=256`, depth-2 double-buffered ring + GPU-`Q8_0` hits **`786.5 µs/hop`** (`2.38×` vs serial pageable FP16 / `1.76×` vs FP16 ring / `4.38×` vs single-hop FP32, `d=4096` WC) and **`1,475.9 µs/hop`** (`2.40×` vs serial pageable FP16 / `1.80×` vs FP16 ring / `4.48×` vs single-hop FP32, `d=8192` WB) at **`45.43–45.59 dB`** Gaussian / **`41.26–41.92 dB`** outlier-spiked SQNR; SSE4.2 CRC-32C runs **`10.6×–11.6×`** faster (`9.15–10.02 GB/s`; `10.8×` at `2.125 MiB`), with **`231,685`** host assertions (`0` fail) and **`0`** TSan races (`4,096/4,096` frames). All 4 GPU paths of `I3` `q8_0-planar@1` pass live (`hip_wave32` `0`-spill `PASS` `11/11` neg, headerless shim; `opencl_rdna4` **bitwise identical** AMD PAL == B70 NEO; `sycl_esimd` passes `1` positive vector + `1` negative check on B70 after 1-token `const` fix). [Wave S3 receipt](results/hybrid-win11-wave-s-wc-ring-and-ikc-examples.md)
- **Wave 6B (`54ce0c7b92`) — Lossless Wide Split-K default-on, Devstral-Small-2-24B (`mistral3`), Venus `IQ2_S` & Step 125 TU hygiene:** `ARC_WIDE_SPLITK_LOSSLESS` flips to default **`true`** (`4×2048, gen=128`: `Gemma-4 E4B` **`1.9585×`** ABBA / **`1.9373×`** unset vs `=0` exact, `Qwen3-4B` **`2.0286×`** `512/512` exact in Wave 6A, `Devstral-Small-2-24B` `mistral3` **`29.71 tok/s`** balanced / **`29.69 tok/s`** lossless / `8300` ctx `381.4` PF / **`1.2700×`** vs non-Split-K exact `58.65` vs `46.18 tok/s`; `DMESG DELTA=0` on clean runs, one earlier script-typo `SIGKILL` caused a `bcs` reset), `Agent-Venus-35BA3B IQ2_S` runs live at **`118.05 tok/s`** lossless (`13.54 GiB`, `mtp=2`, `51.6%` accept), `qwen35 wide2` fails fast (`rc=2` in **`0.690–0.703 s`** before weight load), and Step 125 extracts `arcane/include/runtime/host_cache_gguf_policy.hpp` (`0` TU-coupling violations). [Wave 6B receipt](results/wave6b-step125-mistral3-qwen35-lossless-gate-steve-b70s.md)
- **Wave 7 (`701432d90a`) — Linux B70 `IKCXV01` `7/7`, Early Reduction + TwinCore + `w23e` green:** Live Card-0 Linux Arc Pro B70 strict-FP32 `IKCXV01` passes **`7/7`** (**`139.85–142.84 dB`** GQA / **`120.91 dB`** `Q4_K` SwiGLU, `0` spills, `DMESG DELTA=0`), adds MIT-0 host prototypes `early_reduction_policy.hpp` & `twincore_cpu_expert.hpp` (**`2,873`** checks, `0` fail, ASan+UBSan) plus `tools/moe_footprint_cost.py` (`10/10 OK`), and turns `w23e` `icpx 2026.3` green (**`6/6`** Inkling CI scripts). [Wave 7 receipt](results/wave7-ikcxv01-b70-er-twincore-k1-w23e-steve-b70s.md)
- **Upstream Wave 8–9 (`ed917334e2` / `5a407f85f0`), `R11`/`R11B`–`R13` Win11 & `Arcane Desktop` (`53426a8`):** `I2` scanned **`370` source files** with **`0` findings**; `I3` `sycl_esimd_dot` passed **`25/25`** live on Linux B70; `BMG-G31` `dpas.8x8` FTZ canary caught the `icpx 2026.3` functor trap (use lambda `fp_control<>` instead of `add_ir_attributes_function`); real B70 `Qwen3-4B` `LoomKV TileStream` (`75.5 MB` FP16 KV wire size ratio vs raw FP16; lower is smaller) measured **`0.7012×`** after **lossy BF16 RNE** rounding (`fb=0`; lossless only vs the rounded BF16 bytes), **`0.8822×`** **true lossless native FP16-exp `6b-SG16-3b`** (`fb=0`, `0`-ULP, `11.8%` savings), vs **`1.0006×`** raw FP16 fallback ([Wave 8](https://github.com/steveseguin/b70-optimization-lab/blob/5a407f85f08598c77c4b989804038e96bec6492b/results/wave8-i3-i2-dpas-k1-k8-loomkv-h1-coda-steve-b70s.md) · [Wave 9](https://github.com/steveseguin/b70-optimization-lab/blob/5a407f85f08598c77c4b989804038e96bec6492b/results/wave9-m2-k15-k1-phase2-baseline-fp16-loomkv-steve-b70s.md)). Clean-room Win11 **`R11`/`R11B`** (`da11a0b6be`, `118,769,235 B`, `cf7cf8f7…`, `199/199` SHA) verified bundled `Pillow 13.1.0` PNG+JPEG **`10/10`**, `<tool_call>` **`6/6`**, `Ajax-9B` zero-flag + 2-turn tool calls, `slots=2` `DC>0`, `1-tok dc==0.0`, and **`0` `WHEA 17`** (`wevtutil /f:xml` UTC fix & `cline` clamp landed in `52387b09fc`, separate re-test of these two fixes not yet recorded; `R13` bare-`PATH` launch verified, Dell T2 `R13-G31`: **`72/72`** `I7 v1.1` Grand Slam, **`0` `WHEA 17`** across `3h25m`). **`Arcane Desktop`** (`53426a8`): **`4,953/4,953`** smoke tests PASS (**`29 of last 30`** Hosted Windows CI runs green, `0` `.xaml`).

</details>

- **Zero-friction `role="lora"` catalog (`b38c7a37c8`):** `b70 pull ajax-9b && b70 run ajax-9b` auto-downloads and auto-attaches `ajax-adapter-f32.gguf:1.0` with pinned HF SHA-256s (pass `--no-lora` only for the unadapted base). Same commit adds pinned catalog entries for **`Agent-Venus-35BA3B`** and **`Agnes-3.1-Flash`**.
- **One unified zero-Python Windows 11 portable ZIP:** [`arcane/scripts/make_windows_release.ps1`](arcane/scripts/make_windows_release.ps1) (`-EmbedPythonZip`) ships `bin/`, `serve/` (**10/10** Linux parity incl. [`connect_exporters.py`](arcane/serve/connect_exporters.py)), embedded `python/` with `._pth`, `cli/b70`, `b70-cli.cmd`, [`tools/contrib_kit.ps1`](tools/contrib_kit.ps1), and [`tools/gguf_security_preflight.py`](tools/gguf_security_preflight.py) in **one archive**.
- **Gemma-4 `Q5_1` fix, circular SWA ring & multi-slot batched MTP (`e9ae80187f`):** Batched drafting & verification across `slots > 1` (up to `B=64` / `R <= 256` packed rows, linear and circular SWA KV rings) with **`GEMMA4_WIDE_MTP_GPU_PASS cases=3256`**, **`CPU_WIDE_MTP_HARNESS_PASS checks=61872`**, `0` new spills/faults ([wide MTP receipt](results/gemma4-wide-mtp-steve-b70s.md)), plus the `Q5_1` (`type 7`) / `--wide-bench 4` / CLI BOS fixes ([Gemma-4 3-bug receipt](results/gemma4-3bugs-q51-wide4-bos-steve-b70s.md)).
- **Hybrid `Intel B70 + AMD RX 9060 XT` — Wave O Split-K `PP_PIPE`, 57-HSACO `gfx1200` hill-climb, Wave P3 fused `Q4_K` SwiGLU/Down+Res & live Win11 Wave 5 Muse check:** Wiring 0-spill Split-K `S=16` decode into the hybrid OpenCL plugin (`512/512` exact greedy tokens: `448/448` w/ byte-identical UTF-8 across 7 pair-vs-solo runs + `64/64` exact token IDs on 1 solo cross-check; scratch harness, zero plugin edits) drives `Qwen3-30B-A3B` (`46/2`, `c=256`) at `M=2048` to **`20.87 tok/s`** decode (**`3.73×`** vs legacy, **`2.44×`** vs Wave N, roughly ties solo B70 `20.68 tok/s` at `1.009×`) and **`18.79 s`** E2E (`1.69×` vs legacy, `1.045×` vs solo `19.63 s`), and at `M=4096` to `15.85 tok/s` (`3.04×` vs Wave N; `0.928×` vs solo `17.08 tok/s`) and **`38.14 s`** E2E (beats solo B70 TTFT `35.77 s` & E2E `39.46 s`); `Qwen3-8B` (`32/4`, `c=128`) hits **`36.77 / 34.51 / 30.57 tok/s`** (`1.90× / 2.86× / 4.10×` vs legacy, `1.08–1.12×` vs solo B70 across `M=512..2048`). On `gfx1200`, Wave O's IKC-gated **57-HSACO** hill-climb (`53 pass / 3 warn / 1 fail`) hits **`298.31 GB/s`** cold `126 MiB` `Q4_K` GEMV (**`98.2%`** of `303.73 GB/s` raw ceiling, `2.03×` vs baseline); follow-up **Wave P3** (scratch harness, not merged into the plugin) passes **`42/43`** unique HSACOs (`0` spills / `0 B` scratch / `0` `scratch_*` ops; negative control `neg_scratch_swiglu_ctrl` caught as `warn`, `272 B` / `17` ops), cutting `gate+up` VGPRs `110 → 83` (**`+15.4%`** cold `216 MiB` MoE), hitting **`3.92×` GPU** MoE SwiGLU (`24 → 1`, R2 `0.0466 ms` / `303.8 GB/s`), **`1.91×` GPU** MoE Down+Res (`17 → 1`), **`1.24–1.27×`** `M=8/16` SwiGLU GEMM (**`3,284.0 GFLOP/s`**; Down+Res GEMM is a wash at 70B, `0.976–0.994×`), **`1.105–1.120×`** live 80L 70B-geometry AMD `24L` (`168 → 72` launches, rotating slab; `6.47 → 6.66 tok/s @ 4K`), and dual-bounded projected full-resident `42.56 GB` 70B `Q4_K_M` (`56/24+AMD_lm`, no local 70B GGUF) isolated/live bounds **`5.13/5.23` (`4K`) · `4.25/4.32` (`8K`) · `3.17/3.21 tok/s` (`16K`)**; live bound `4.15× / 6.01× / 8.24×` vs legacy. OpenCL Wave P3 E2E holds **`384/384`** exact greedy tokens (`Qwen3-8B M=512` `36.92 tok/s` vs `33.10` solo B70; `30B-A3B` flat within noise because MoE was already fused in OpenCL Wave O3 and `46/48` layers sit on B70). Live Win11 solo B70 `Muse-Glimmer-1.5-30B-INT4-Q4_K` (`arcane.exe` Wave 5): `balanced q8_0` **`448.5 tok/s` PF** (`4.93×` vs `lossless f16` `91.0`) / `35.28 tok/s` DC (`14.15 GiB`); **`+ dflash`**: **`605.6 tok/s` PF / `90.52 tok/s` DC (`2.57×` vs non-draft)** (`15.97 GiB`, `rc=0`). [Wave P3 receipt](results/hybrid-win11-wave-p-fused-q4k-swiglu-down-residual.md) · [Wave O receipt](results/hybrid-win11-wave-o-70b-e2e-and-gfx1200-hillclimb.md) · [Wave N receipt](results/hybrid-win11-wave-n-real-prompt-and-70b-flash-gqa.md) · [Wave M receipt](results/hybrid-win11-wave-m-gqa-pp-pipe-and-b70-w5.md) · [Wave G receipt](results/hybrid-win11-wave-g-split-and-moe-prefill.md)
- **Dell T2 Win11 `R10B`/`R10C` Wave 5 (`64K ctx` allocated & live `19–20 ms` vision):** `Agent-Venus-35BA3B` `64K ctx` `1,870.0 PF / 152.16 DC` (`ll-f16`, `23.00 GiB`) & `2,749.9 PF / 146.20 DC` (`bal-q8`, `23.04 GiB`), live `mmproj 224×224` (`BF16`) **`19 ms`**; `Agnes-3.1-Flash` `64K ctx` `2,794.6 PF / 197.00 DC` (`ll-f16`, `26.32 GiB`) & `5,392.7 PF / 197.63 DC` (`bal-q8`, `26.37 GiB`), live `mmproj 224×224` (`F16` as reported; catalog is `BF16`) **`20 ms`** — shared `R10C` suite `6/6 PASS`, `0` WHEA 17 delta, `pfAlloc` flat `2,944 MiB`. [R10B/R10C receipt](results/windows-b70-wave5-r10b-agnes-venus-ajax.md)
- **`MiniCPM-o 5.5` live 1080p Omni:** Fresh full-detail `1080p` OCR runs at **`5.12 FPS` Balanced** (`195.17 ms`, `5.10 FPS` photo, FP16 LayerNorm) vs **`2.72 FPS` Lossless** (`367.99 ms`, FP32 LayerNorm), plus opt-in `exact_slice_cache` (**`19.50 FPS` encode / `18.28 FPS` wall** Balanced, `11.95 FPS` encode Lossless, `8/8` bit-exact) and Stage 5 speech (`27.63 ms` standalone talker, `62.80 ms` live `token2wav_ref`). [Live omni report](results/minicpmo55-w75m5m-slice-cache-realtime-e2e-steve-b70s.md)
- **`Mistral 5 Nano (NemoChonk 95B)` dual-naming & EP2/EP4:** `1× B70` `PREWARM=ram` hits **`68.68 tok/s`** Lossless (`warm_os_cache` `33.56–33.96 tok/s`, [NC7](results/nemochonk-1x-wave7.md)); `4× B70` 100% VRAM-resident EP4 hits **`120.72 tok/s`** coding decode ([EP2/EP4](results/nemochonk-2x-4x-vram-ep-steve-b70s.md)); host prefix cache delivers **`76.61×–96.54×`** Engine `24K` TTFT ([cache](results/nemochonk-host-prefix-cache-steve-b70s.md)).
- **`IKC v2` (`1537421400`, MIT-0 / Apache-2.0):** [`ikc.pyz`](https://neural.download/ikc/) v2.0.0 (**`175,709 B`**, SHA-256 `5ee54e01ce7509fa3fbbfe7687967008da847ada84e2f6d1b12b56e09bbcabef`, `audit-pack` `XE2001–XE2006` / `IKC006–IKC007` / `NUM001–NUM006` + `apple-metal` + `init` / `--sarif` / `--badge`), zero-`malloc` C99 SDK (**`89/89`**) + numerics canary (**`2,164/2,164`** MSVC + GCC ASan/UBSan), **`subgroup-528`** cross-vendor canary (**`101/101`**), Wave O **57-HSACO** `gfx1200` hill-climb gate ([Wave O receipt](results/hybrid-win11-wave-o-70b-e2e-and-gfx1200-hillclimb.md)), Wave P3 **`42/43`** fused `Q4_K` SwiGLU/Down+Res HSACO gate (`42` clean + `1` deliberate negative control; [Wave P3 receipt](results/hybrid-win11-wave-p-fused-q4k-swiglu-down-residual.md)), and pure C99 **`ikc_iq_lut_ref`** (`516,510/516,510` GCC/Clang, `129,060/129,060` bit-exact vs `llama.cpp e65d5a0c`; reference archive pending `main` merge link).
- **IKC Wave Q3, same math checked on Intel and AMD:** `7/7` `IKCXV01` cases pass within tolerance on both B70 (`Xe2` SG16) and RX 9060 XT (`gfx1200` Wave32) (`139.10–144.96 dB` SQNR vs FP64, `0` NaN/Inf; fast-`exp2` `6/6` Flash-GQA + B70 fast SwiGLU also pass). Outputs are `19.9%–31.2%` bitwise equal, with overall `rel_l2 = 9.48e-08–1.49e-07` (`136.56–140.46 dB`). All 4 tolerance profiles pass; `cuda_mma_sm75` is a tolerance profile only, with no live NVIDIA run in Wave Q3. `163,043` C99 assertions pass on WSL GCC ASan/UBSan + Win11 MSVC `/W4`, `5/5` Python OK, `4/4` fail-closed tamper rejections, and `51/51` clean production `gfx1200` HSACOs (`42` Wave P3 + `9` Wave Q3) scan with `0` spills / `0 B` scratch (`neg_scratch_swiglu_ctrl` caught separately). [Receipt](results/hybrid-win11-wave-q-ikcxv01-cross-vendor-and-35-of-35.md) · [IKC proof](https://neural.download/ikc/#ikcxv01-wave-q)
- **Oversight Console `/ui`, `b70 connect`, diagnostics & safety:** `b70 connect [app]` (`4ca12270d9`; `.\b70-cli.cmd connect` on the unified Win11 ZIP) emits audited configs for all 6 active apps (`claude_code`, `codex`, `opencode`, `cline`, `odysseus`, `ssn`) with `--json`, `--write-dir`, wildcard-bind rejection, and `/v1` vs **NO `/v1`** hints (`cline` `maxTokens <= contextWindow` clamped in `52387b09fc`). `b70 doctor --json v2` (locale-immune `wevtutil /f:xml` UTC timestamps in `52387b09fc`), `GET /v1/doctor`, `/v1/fit` host-mapped PLE/Engram separation, [`gguf_security_preflight.py`](tools/gguf_security_preflight.py), and stdlib [`connect_exporters.py`](arcane/serve/connect_exporters.py) are bundled in both Win11 ZIP and Linux tarballs as of `52387b09fc`.

## Supported models

Newest first. Every setup in this table ran on real **Intel Arc Pro B70 (32 GB)** cards.

| Model | Good for | Tested weights and B70 cards | Speed snapshot (exact regime) | Tuning | Details |
| --- | --- | --- | --- | --- | --- |
| **[Ajax-9B](https://neural.download/models/ajax-9b-pewdsiepie.html)** *(PewDiePie)* | Chat, images, Odysseus tools | Q4_K_M + **auto-attached** `role="lora"` (`ajax-adapter-f32.gguf:1.0`) + optional `--vision`: **1 card** | `~45 w/s` (`61.17 tok/s` w/ LoRA, Lossless Linux); `84.08 tok/s` unadapted base (`84.46` `:0.0` bit-exact). *(No extra flags with `b70 pull ajax-9b && b70 run ajax-9b`!)* | Tuned | [Results](results/ajax9b-gguf-lora-steve-b70s.md) · [Guide](https://neural.download/learn/windows-ajax-9b-odysseus.html) |
| **[Agent-Venus-35BA3B](https://neural.download/models/agent-venus-35ba3b.html)** | Chat, images, coding | Q4_K_M (**Win11 `R10B`/`R10C` Wave 5, 1 card**); IQ2_S & IQ2_XS (**Linux, 1 card**) | Win11 `R10B`/`R10C` Q4_K_M: **`152.92` (8K) / `152.16` (64K ctx) tok/s Lossless**, **`146.20 DC / 2,749.9 PF` Bal `q8` 64K ctx**, `261.82` wide-4 exact, **`19 ms` live vision** (`BF16`), `0` uncorr. `WHEA 17` (`0` delta R10C). Linux `IQ2_S` (Wave 6B): **`118.05 tok/s`** Lossless (`13.54 GiB`, `mtp=2`, `51.6%` accept). Linux `IQ2_XS`: `110.64 tok/s`, `223.0` PF. | Tuned | [Win11 R10B/R10C](results/windows-b70-wave5-r10b-agnes-venus-ajax.md) · [Wave 6B IQ2_S](results/wave6b-step125-mistral3-qwen35-lossless-gate-steve-b70s.md) · [Linux IQ2_XS](results/hybrid-phase4c-p2p2-qual1537-venus-agnes-b70-turind8.md) |
| **Devstral-Small-2-24B** *(Apache-2.0)* | Coding | `mistral3` (**Linux, Wave 6B, 1 card**) | **`29.71 tok/s`** Balanced / **`29.69 tok/s`** Lossless (`ctx=4096`, `14.28 GiB`, warm load `11.47 s`); `8300` ctx `381.4 tok/s` PF; `4×2048` Lossless Wide Split-K **`1.2700×`** vs non-Split-K (`58.65` vs `46.18 tok/s`, `GREEDY_EXACT=True`). | New | [Wave 6B receipt](results/wave6b-step125-mistral3-qwen35-lossless-gate-steve-b70s.md) |
| **[Agnes-3.1-Flash](https://neural.download/models/agnes-3-1-flash.html)** | Chat, images, coding | Q4_K_M (**Win11 `R10B`/`R10C` Wave 5, 1 card**); IQ2_S (**Linux, 1 card**) | Win11 `R10B`/`R10C` Wave 5 Q4_K_M: **`196.69` (8K) / `198.41` (32K) / `197.00` (64K ctx) tok/s Lossless**, **`197.02 DC / 5,477.7 PF` Bal `f16` 8K (+39.8% vs R8D)**, **`197.63 DC / 5,392.7 PF` Bal `q8` 64K ctx**, **`260.95` wide-4 exact**, **`20 ms` live vision** (`F16` as reported), `0` uncorr. `WHEA 17` (`0` delta R10C). Linux IQ2_S Lossless (`mtp=2`): `150.97 tok/s` (`79.2%` accept). | Runs | [Win11 R10B/R10C](results/windows-b70-wave5-r10b-agnes-venus-ajax.md) · [Linux receipt](results/hybrid-phase4c-p2p2-qual1537-venus-agnes-b70-turind8.md) |
| **[MiniCPM-o 5.5](https://neural.download/minicpm-o.html)** | Chat, live 1080p vision, speech in/out | Q4_K_M: **1 card** | Fresh 1080p OCR: **`5.12 FPS` Balanced** (`195.17 ms`) vs **`2.72 FPS` Lossless** (`367.99 ms`). Opt-in slice cache: `19.50 FPS` enc Bal / `11.95` enc LL. *(v2.11+)* | Deep | [Results](results/minicpmo55-w75m5m-slice-cache-realtime-e2e-steve-b70s.md) · [Guide](https://neural.download/learn/minicpm-o-55-omni.html) |
| **Mistral 5 Nano (NemoChonk 95B)** | Chat, coding | UD-Q4_K_XL + MTP: **1 card** (`~45 GiB` RAM) or **2 / 4 cards** VRAM-resident EP2/EP4 | `1×` Lossless `PREWARM=ram`: **`68.68 tok/s`** (`warm_os_cache` `33.56–33.96 tok/s`). `4×` EP4 VRAM-resident: **`120.72 tok/s`** coding decode (`0` expert H2D). | Tuned | [1× NC7](results/nemochonk-1x-wave7.md) · [EP2/EP4](results/nemochonk-2x-4x-vram-ep-steve-b70s.md) · [Prefix cache](results/nemochonk-host-prefix-cache-steve-b70s.md) |
| **MiniMax-H3** | Video + stereo sound | BF16 (pruned) + INT8 text encoder: **2 or 6 cards** | Two clips at a time per pair of cards | Deep | [Results](results/minimax-h3-duet-wave62.md) |
| **LTX 2.5 22B** | Video + stereo sound | BF16 distilled: **4 or 6 cards** | Sound and picture in one run | Deep | [Results](results/ltx25-speed-wave58c.md) |
| **Muse Glimmer 1.5 30B** | Chat, images | INT4 Q4_K: **1, 2 or 4 cards**<br>UD-Q4_K_XL, UD-Q5_K_XL, GSQ-RCO-IQ3_XXS: **1 card** | DFlash-2 draft; up to 16 slots on 1 card | Deep | [Results](results/muse-glimmer-1x-3quant-scorecard.md) |
| **DeepSeek V4.1 Flash 1214 748B** *(MIT)* | Chat, code | UD-IQ2_XXS: **1 to 6 cards**<br>UD-Q3_K_XL: **4 or 6 cards**<br>GSQ-RCO-IQ2_XXS: **6 cards** | DSpark draft on 6× UD-IQ2_XXS; RAM/NVMe offload Lossless DSpark [on hold](results/2026-12-19-glimmer-deepseek.md#checks) (`--no-drafter`) | Deep | [Results](results/deepseek41-wave33.md) |
| **Qwen4 35B-A3B** | Chat, images, video in | XeBit4, UD-Q4_K_XL, GSQ-RCO-IQ3_S: **1, 2 or 4 cards**<br>BF16: **4 cards** | DFlash-2 / DBlaze-V4 or MTP; 6× TP1 tested | Deep | [Results](results/wave63-minimax-vae-bf16-dblaze-v4.md) |
| **Inkling-2-Mini** | Chat, images | UD-IQ4_XS (NVFP4 experts): **1, 2 or 4 cards**<br>GSQ-RCO-IQ2_S: **1 card** | DFlash-2 draft; 6× TP1 tested | Deep | [Results](results/code-swarm-wave26b.md) |
| **Gemma 4 E4B** | Chat, images, audio | UD-Q8_K_XL, Q4_K_M + MTP + `mmproj-BF16.gguf`: **1 card** | Verified Win11 `1× B70` & [Intel Xe1 HTTP smoke](results/windows-344-native-http-smoke.md) | Runs | [Command](https://neural.download/downloads.html?model=gemma-e4b&cards=1#configurator) |
| **Gemma 4 26B-A4B** | Chat | UD-Q8_K_XL, UD-Q4_K_XL (`Q5_1` fixed): **1 or 2 cards** | MTP draft + circular SWA ring (`12×4K` on 1× B70) | Tuned | [Results](results/gemma4-3bugs-q51-wide4-bos-steve-b70s.md) |
| **Gemma 4 12B** | Chat, images | Q8_0: **1 card** | Bring your own GGUF file | Tuned | [Results](docs/release-notes/arcane-v1.6-universal.md) |
| **LFM2.5 24B-A2B & 2.6B** | Chat | Q8_0: **1 card** | Prompt lookup; optional DSpark in `bin/arcane` | Tuned | [Results](results/lfm25-1x-wave2.md) · [Draft](results/lfm25-dspark-wave67.md) |
| **LFM3 1.7B & LFM2-VL 1.6B** | Small chat / OCR | NVFP4 / Q8_0: **1 card** | Prompt lookup / vision helper | Tuned | [All speeds](#speeds-for-every-model) |
| **Qwen3.8 27B** | Chat, images, video in | Q4_K_M: **1, 2 or 4 cards** · Q8_0: **1 or 2 cards** | MTP draft | Tuned | [All speeds](#speeds-for-every-model) |
| **GLM-4.7-Flash 30B-A3B** | Chat, code | UD-Q4_K_XL: **1, 2 or 4 cards** | Prompt lookup | Tuned | [All speeds](#speeds-for-every-model) |
| **Ornith 1.5 35B-A3B** | Chat, images | Q4_K_M: **1, 2 or 4 cards** | MTP draft | Tuned | [Command](https://neural.download/downloads.html?model=ornith&cards=1#configurator) |
| **Ternary-Bonsai 2.5 27B** | Chat (`5.8 GiB` file) | PTQ1_0: **1 card** | MTP draft | Tuned | [Command](https://neural.download/downloads.html?model=bonsai&cards=1#configurator) |
| **MiniCPM5 2B** | Small chat | Q4_K_M: **1, 2 or 4 cards** | Up to 16 batched chats tested | Runs | [All speeds](#speeds-for-every-model) |

*A **draft** is a tiny helper that guesses the next words to speed up replies. **Tuning:** Deep = custom kernels; Tuned = model-specific GPU code; Runs = shared kernels. **Also runs:** Ornith 1.5 9B, Qwen3.5 4B/9B, DeepSeek-Coder-V2-Lite, Nemotron 3.5 Bolt E4B, Qwen2.5-Coder 0.5B, SmolLM2 135M.*

### Should work, not tested yet

The engine accepts these, but we have **no verified receipts yet** (`N/A`). Please [share a report](CONTRIBUTING.md#before-opening-an-issue-discussion-or-pull-request) if you test them.

- **Intel Arc B580 (12 GB), Pro B50 (16 GB), Pro B60 (24 GB), and B65 Super (32 GB)** — cross-compiled (`bmg_g21` / `G31`), **no native silicon speed claims yet (`N/A`)** ([5-minute zero-PII test guide](https://neural.download/learn/intel-b580-b50-b60-testing.html))
- **MiniMax-H3** on four cards · **Gemma 4 26B-A4B** on four cards
- **DeepSeek V4.1 Flash 1214** in UD-IQ1_S, UD-IQ1_M, UD-Q2_K_XL, UD-IQ3_XXS, UD-IQ3_S, UD-Q4_K_XL, UD-Q8_K_XL, Q8_0, BF16, and AD-IQ1_M
- **Qwen3.8 27B** UD-IQ4_XS, **LFM2.5 24B-A2B / 8B-A1B** Q4_K_M, **LFM3 1.7B** Q8_0, **MiniCPM5 2B** Q8_0, and other **Llama, Qwen2, Qwen3, Qwen3 MoE, and Phi-3** GGUFs

<a id="supported-architectures"></a>

<details>
<summary>Check a local GGUF file: 20 model families, weight formats & drafting methods</summary>

Run `b70 inspect /path/to/model` to inspect a local file. The [current source](arcane/README.md#supported-models) reads **20 GGUF model families**:

`qwen4exp`, `inkling2`, `inkling2_loop`, `qwen35`, `qwen35moe`, `gemma4`, `glm4moelite`, `deepseek2`, `deepseek41`, `muse-glimmer`, `nemochonk`, `lfm3`, `lfm2`, `lfm2moe`, `llama`, `qwen2`, `qwen3`, `qwen3moe`, `phi3`, and `minicpm5`.

Only `qwen4exp` also loads a safetensors folder (XeBit4 or BF16). The [weight format table](arcane/README.md#weight-formats) lists the rest: `Q2_K` to `Q6_K`, `Q8_0`, `IQ1` to `IQ4`, `Q5_1` ([Gemma-4 receipt](results/gemma4-3bugs-q51-wide4-bos-steve-b70s.md)), NVFP4, Prism, and XeBit4. Note that mixed `ffn_gate_exps` / `ffn_up_exps` types (such as Bartowski `Agent-Venus IQ2_S`) fail closed cleanly at load.

[Drafting](arcane/README.md#drafting) uses one helper at a time: prompt lookup, MTP, DFlash-2 (incl. DBlaze-V4), or DSpark. Browse non-Arcane lab models in the [model library](https://neural.download/models/#families).

</details>

## 60-second quickstart

**Windows 11 (one unified ZIP, no Python or oneAPI needed):**
Download the unified portable ZIP built via [`make_windows_release.ps1 -EmbedPythonZip`](arcane/scripts/make_windows_release.ps1) (see [Windows 11 guide](https://neural.download/learn/windows-quickstart-ui.html) and [downloads](https://neural.download/downloads.html)), extract to a fresh folder like `C:\Arcane\`, and run:

```powershell
.\b70-cli.cmd doctor
.\b70-cli.cmd pull ajax-9b
.\b70-cli.cmd run ajax-9b
```

**Linux (Ubuntu 24.04 x86-64, Intel GPU driver + Level Zero, Python 3 & curl):**
The [prebuilt <!-- ARCANE_LIVE_DATA:START version -->v2.11<!-- ARCANE_LIVE_DATA:END --> bundle](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v2.11-universal) includes the Intel runtime libraries (no oneAPI install required):

```bash
curl -fsSL https://raw.githubusercontent.com/steveseguin/b70-optimization-lab/main/scripts/install-b70.sh | bash
export PATH="$HOME/.local/bin:$PATH"
b70 doctor
b70 list
b70 pull ajax-9b && b70 run ajax-9b
```

Or try the tiny `qwen3.5-4b` vision starter (the exact steps printed by `install-b70.sh` — leave out `--prompt` for interactive chat, `/exit` to quit):

```bash
b70 pull qwen3.5-4b --vision
b70 info qwen3.5-4b --ctx 8k
b70 run qwen3.5-4b --ctx 8k --prompt "Explain a solar eclipse in one sentence."
```

To open the **Oversight & Management Console** and expose OpenAI, Ollama, and Anthropic APIs on one port:

```bash
b70 serve ajax-9b --port 8001
```

Open **[the `/ui` console](http://127.0.0.1:8001/ui)** and check [server health](http://127.0.0.1:8001/health). In a second terminal, `b70 ui` prints the URL and `b70 top` monitors each card. Stop with **Ctrl+C**. *(Other great 1-card picks: `agent-venus-35ba3b-q4-k-m`, `agnes-3.1-flash-iq2-s`, `qwen4-35b-a3b`, `muse-glimmer-1.5-30b`, `inkling-2-mini`, and `gemma-4-e4b`.)*

### Try the APIs

<details>
<summary>OpenAI, Ollama & Anthropic curl examples (all on port 8001)</summary>

```bash
# OpenAI chat
curl -fsS http://127.0.0.1:8001/v1/chat/completions \
  --json '{"model":"ajax-9b","messages":[{"role":"user","content":"Say hello."}],"max_tokens":128}'

# Ollama chat
curl -fsS http://127.0.0.1:8001/api/chat \
  --json '{"model":"ajax-9b","messages":[{"role":"user","content":"Say hello."}],"stream":false}'

# Anthropic Messages
curl -fsS http://127.0.0.1:8001/v1/messages \
  --json '{"model":"ajax-9b","max_tokens":128,"messages":[{"role":"user","content":"Say hello."}]}'
```

See also [JSON replies](docs/faq.md#constrained-json) and [speech](arcane/README.md#audio-on-the-main-port).

</details>

### Connect Open WebUI & coding agents

<details>
<summary>One-click config exporters & base URLs</summary>

`main` includes `b70 connect [app]` (`4ca12270d9`; `.\b70-cli.cmd connect` on the unified Windows 11 portable ZIP, preparing v2.12 — `v2.11` remains the latest published GitHub Release tag) backed by stdlib [`arcane/serve/connect_exporters.py`](arcane/serve/connect_exporters.py) (`GET /v1/connect/exporters` and the `/ui` **Connect Apps** panel) for all six active integrations: **`claude_code`**, **`codex`**, **`opencode`**, **`cline`**, **`odysseus`**, and **`ssn`** (`@vdoninja/mcp`). Wildcard `--host` binds (such as `0.0.0.0`) are rejected.

```bash
b70 connect                                           # Print all 6 active app configs
b70 connect claude_code --model ajax-9b --ctx 8k --json
b70 connect --write-dir ./arcane-connect-configs --model ajax-9b --ctx 8k
# Windows 11 unified portable ZIP:
.\b70-cli.cmd connect odysseus --auth-required --honor-think-false
```

**Address rule:** keep **`/v1`**: `http://127.0.0.1:8001/v1` for `codex`, `opencode`, `cline`, and `ssn`; Odysseus in Docker uses `http://host.docker.internal:8001/v1`. Use the root URL with **NO `/v1`** (`http://127.0.0.1:8001`) for **`claude_code`** (appends `/v1/messages`) and **Ollama** clients (append `/api/*`). Note `--max-output-tokens` defaults to `16384`; set it below `--ctx`, especially for `cline`. Step-by-step setup: [Connect Your Favorite Apps guide](https://neural.download/learn/connect-agents-and-ssn.html).

| Connection | Base URL | Client settings |
| --- | --- | --- |
| OpenAI | `http://127.0.0.1:8001/v1` | Select the ID from `GET /v1/models`. Choose **Native** function calling on tool-capable models. |
| Ollama | `http://127.0.0.1:8001` | Discover models with `GET /api/tags` and `POST /api/show`. Chat streams by default. |
| Speech to text | `http://127.0.0.1:8001/v1` | Choose OpenAI transcription with an [audio helper](arcane/README.md#audio-on-the-main-port). |

OpenAI chat accepts `tools` and `tool_choice`; `/v1/responses` is also available for modern coding agents. Check `tool_dialect` at `/health`.

</details>

### Multimodal inputs

<details>
<summary>How to send images, video clips and audio</summary>

| Input | How to enable it | What reaches the model |
| --- | --- | --- |
| Images | Keep the matching `mmproj-*.gguf` beside the GGUF weights (or run `b70 pull <model> --vision`). For one slot, the CLI attaches it automatically. Use `--no-vision` to disable it. | Native image embeddings, or OCR and descriptions via a [vision helper](arcane/README.md#images-and-video) on a text model. |
| Video input | Install FFmpeg and send `video_url`. Check `native_video` at `/health`. | Qwen4 and Qwen3.5-family video workers encode ordered frame pairs; MiniCPM-o 5.5 adds live `/v1/realtime` WebSocket video. Other paths get labeled stills. |
| Audio | Start the server with `--audio-helper asr`. Send `input_audio` in chat or upload a file to `POST /v1/audio/transcriptions`. | A speech helper supplies text. Add `--video-audio` to include the soundtrack of a clip. |

[Media formats and request bodies](arcane/README.md#http-and-multimodal-inputs) · [Troubleshooting](arcane/README.md#troubleshooting) · [Downloads](https://neural.download/downloads.html) · [Model guides](https://neural.download/guides.html)

</details>

### Video with sound

<details>
<summary>Generate clips with MiniMax-H3 or LTX 2.5 (advanced, multi-card)</summary>

The <!-- ARCANE_LIVE_DATA:START version -->v2.11<!-- ARCANE_LIVE_DATA:END --> bundle includes **MiniMax-H3** (two or more cards, in pairs) and **LTX 2.5** (four or six cards). They currently take a file of prompt **token numbers** instead of plain text, and weights are downloaded separately.

```bash
b70 video --model minimax-h3 --model-dir /models/minimax-h3 --tokens-file prompt.tokens --out clip
b70 video --model ltx-2.5 --model-dir /models/ltx-2.5 --tokens-file prompt.tokens --out clip --devices 0,1,2,3
```

Add `--dry-run` to preview the command. With six cards, `--duet` runs two MiniMax-H3 clips at once per pair. `--vae-bf16` speeds up the last step with a tiny loss in picture accuracy (`66.14 dB` PSNR). [Release notes](docs/release-notes/arcane-v2.11-universal.md) · [Video speeds](#video)

</details>

## Choose a quality mode

Use `--quality` with `b70 run` or `b70 serve`. *(Explicit `--mode lossless --kv q8_0` warns that compressed KV is not lossless and falls back to `--mode balanced`.)*

| Mode | KV cache | What you get |
| --- | --- | --- |
| **Lossless** · `--quality lossless` | Full 16-bit (`f16`) | **Default.** Same answers your weights produce without lossy shortcuts. |
| **Balanced** · `--quality balanced` | Usually 8-bit (`q8_0`) | Faster, but answers can differ. Glimmer 1.5, DeepSeek 1214, and Inkling keep 16-bit KV. |
| **Speed** · `--quality speed` | As in Balanced | Fastest and least exact. Qwen4 and DeepSeek 1214 can skip some experts. Glimmer uses Balanced. |

Use `--strict-quality` to reject a fallback. Check `mode` and `kv` at `/health`.

## Intel Arc Pro B70 benchmarks

Speeds are in **tokens per second** (`tok/s`; ~0.75 words per token). **Prefill** is how fast a model reads your prompt; **decode** is how fast it writes. Each group uses its own prompts and build, so compare numbers **within a group only**, and never mix **Lossless** vs **Balanced**.

<details>
<summary>Gemma-4 multi-slot batched MTP (e9ae80187f) &amp; Hybrid Intel B70 + AMD RX 9060 XT preview</summary>

### Gemma-4 multi-slot batched MTP (`e9ae80187f`)

Extends Gemma-4 speculative decoding (`MTP`) to concurrent multi-slot batched drafting & verification (`WM`, `slots > 1`, up to `B=64` / `R <= 256` packed rows per pass on linear and native circular SWA KV rings). [Wide MTP receipt](results/gemma4-wide-mtp-steve-b70s.md) · [Gemma-4 3-bug receipt (`Q5_1`, `wide4`, BOS)](results/gemma4-3bugs-q51-wide4-bos-steve-b70s.md)

| Verification gate (Card 0 / CPU ASan+UBSan) | Result | Key details |
| --- | --- | --- |
| Card-0 GPU parity (`test_gemma4_wide_mtp_gpu`) | **`3,256 / 3,256 PASS`** | `23,358` row checks, `0` bit diffs, `0` new spills/private/thread-buffer, `dmesg` fault delta `0` |
| CPU harness (`test_gemma4_wide_mtp_cpu.py`) | **`61,872` checks PASS** | Mixed `k_i`, rewind, `B=64`/`R=256`, ring wrap, OOM rollback, `B70_GEMMA4_WIDE_MTP=0` |
| Circular SWA ring (`12×4K`, v2.12 draft) | **`12 / 12 PASS`** | `3.42 GiB` static SWA KV saved; [draft v2.12 notes](docs/release-notes/arcane-v2.12-universal.md) |

### Hybrid `Intel B70 + AMD RX 9060 XT` preview (Win11)

Measured on Windows 11 with Intel Arc Pro B70 (`32 GiB`, `32.0.101.9261`) + AMD Radeon RX 9060 XT (`16 GiB`, `gfx1200`). [Wave Q3 cross-vendor `IKCXV01` receipt](results/hybrid-win11-wave-q-ikcxv01-cross-vendor-and-35-of-35.md) · [Wave P3 receipt](results/hybrid-win11-wave-p-fused-q4k-swiglu-down-residual.md) · [Wave O receipt](results/hybrid-win11-wave-o-70b-e2e-and-gfx1200-hillclimb.md) · [Wave G receipt](results/hybrid-win11-wave-g-split-and-moe-prefill.md) · [Wave F 8B](results/hybrid-win11-qwen3-8b-q4km-b70-rx9060xt.md) · [Wave F 30B](results/hybrid-win11-qwen3-30b-a3b-q4km-b70-rx9060xt.md)

| Model & layer split | Solo B70 | B70 + RX 9060 XT | Speedup | Parity vs solo B70 |
| --- | ---: | ---: | ---: | --- |
| `Qwen3-8B` (`32/4`, `M=512 / 1024 / 2048`, Wave P3 OpenCL fused) | `33.10 / 31.20 / 28.42 tok/s` | **`36.92 / 34.51 / 30.42 tok/s`** | `1.07–1.12×` vs solo; flat vs Wave O (within ~1%) | `64/64` each (`txt_eq=True`) |
| `Qwen3-30B-A3B` (`46/2`, `M=512 / 1024 / 2048`, Wave P3 OpenCL) | `24.47 / 23.09 / 20.68 tok/s` | **`24.79 / 23.35 / 20.85 tok/s`** | `1.008–1.013×` vs solo; flat vs Wave O | `64/64` each (`txt_eq=True`) |
| `Qwen3-30B-A3B` (`46/2`, `M=2048`, Wave O `PP_PIPE` + Split-K `S=16`) | `20.68 tok/s` (`19.63 s` E2E) | **`20.87 tok/s`** (**`18.79 s`** E2E) | **`1.009×` DC / `1.045×` E2E vs solo** (`3.73×` vs legacy, `2.44×` vs Wave N) | `64/64` exact (`txt_eq=True`) |
| `Qwen3-30B-A3B` (`46/2`, `M=4096`, Wave O `PP_PIPE` + Split-K `S=16`) | `17.08 tok/s` (`39.46 s` E2E) | `15.85 tok/s` (**`38.14 s`** E2E) | `0.928×` DC / **`1.035×` E2E vs solo** (`3.04×` vs Wave N) | `64/64` exact (`txt_eq=True`) |
| `Qwen3-8B` (`32/4`, `M=512 / 1024 / 2048`, Wave O Split-K `S=16`) | `32.88 / 31.10 / 28.19 tok/s` | **`36.77 / 34.51 / 30.57 tok/s`** | **`1.08–1.12×` vs solo** (`1.90–4.10×` vs legacy) | `64/64` each (`txt_eq=True`) |
| `Qwen3-8B-Q4_K_M` (`30/6` + AMD `lm_head`, `M=5`, `ctx=128`, Wave G) | `36.20 tok/s` | **`39.88 tok/s`** | **`1.102×`** | `24/24` exact (`rel_L2=2.428e-5`) |
| `Qwen3-30B-A3B-Q4_K_M` MoE (`45/3` + AMD `lm_head`, `M=5`, `ctx=128`, Wave G) | `25.84 tok/s` | **`26.77 tok/s`** | **`1.036×`** | AMD `1.57×` faster/layer |
| `Qwen3-30B-A3B-Q4_K_M` MoE (`46/2`, `M=64` prefill opt vs AMD base) | `20.65 ms` AMD base | **`12.28 ms`** AMD opt | **`1.68×`** (`2.22×` total GPU tracked) | `32/32` exact (`rel_L2=8.111e-5`) |
| `Qwen3-8B-Q4_K_M` (`34/2`, Wave F earlier) | `36.14 tok/s` | `38.95 tok/s` | `1.08×` | `24/24` exact |
| `Qwen3-30B-A3B-Q4_K_M` MoE (`46/2`, Wave F earlier) | `25.84 tok/s` | `26.35 tok/s` | `1.020×` | `24/24` exact |

*Note: Wave O and Wave P3 rows use scratch-only harnesses, not yet merged into `arcane/plugins/hybrid/`. Wave P3 also hits `1.105–1.120×` on live 80L 70B-geometry AMD `24L` (`168 → 72` launches, rotating slab; `44.29 → 40.08 ms` at `4K`, `6.47 → 6.66 tok/s`) and projects `5.13/5.23`, `4.25/4.32`, `3.17/3.21 tok/s` for full-resident `42.56 GB` 70B `Q4_K_M` (`56/24+AMD_lm`, no local 70B GGUF). For `Qwen3-8B M=2048` legacy serial, median decode was `7.45 tok/s` (`134.30 ms/tok`) vs mean `5.09 tok/s` (`196.52 ms/tok`, `~3.9 s` tail jitter).*

</details>

<details>
<summary>Video generation (MiniMax-H3 &amp; LTX 2.5)</summary>

### Video

MiniMax-H3 was measured on December 28, and LTX 2.5 on v2.8.

| Model | Cards | Weights | What it made | Time |
| --- | ---: | --- | --- | ---: |
| [MiniMax-H3](results/minimax-h3-duet-wave62.md) | 6 | Pruned BF16, INT8 text encoder | 960×544, 124 frames, stereo sound, 50 steps | **170.87 s per clip**, six clips at once |
| [LTX 2.5](results/ikc-phase0c-wave71.md) | 4 | BF16, distilled | 256×256, 145 frames, stereo sound | **5.03 s**. ComfyUI took 5.24 s on the same cards |

The optional `--vae-bf16` decoder for MiniMax-H3 ran that step 2.55× as fast on two cards (`66.14 dB` PSNR). [How we checked](results/wave63-minimax-vae-bf16-dblaze-v4.md)

</details>

<details>
<summary>Muse Glimmer 1.5, DeepSeek V4.1, 6-card swarm, longer windows &amp; pictures</summary>

### [Prefill and decode speeds](https://neural.download/#recent-benchmarks)

Source builds, December 2026, one chat at a time. The [website](https://neural.download/#recent-benchmarks) shows these as charts.

**Muse Glimmer 1.5 30B on one B70.** Weights: UD-Q5_K_XL (`20.3 GiB`). Draft: DFlash-2 Q4_K_M. [Test details](results/muse-glimmer-1x-3quant-scorecard.md)

| Test | Lossless | Balanced |
| --- | ---: | ---: |
| Prefill, 8K prompt | 784.3 | 1,953.6* |
| Prefill, 262K prompt | 469.5 | 962.0* |
| Decode with draft, 12 short prompts | 55.5 | 128.6 |
| Decode without draft, 8K prompt | 23.8 | 24.7* |
| Decode without draft, 262K prompt | 12.1 | 19.0* |

\* Uses 8-bit memory (`Q8_0` KV) with extra engine settings listed in the test. Smaller `UD-Q4_K_XL` decodes faster with draft: `63.5` Lossless and `168.1` Balanced.

**Several Muse chats on one card (`--slots 16`).** [Test details](results/muse-glimmer-1x-wave2an.md) · [16-slot support](results/muse-glimmer-1x-wave-p1a.md)

| Decode, 8 chats together (16-bit KV, no draft) | Lossless | Balanced |
| --- | ---: | ---: |
| UD-Q5_K_XL | 112.9 | 195.2 |
| UD-Q4_K_XL | 107.9 | 273.6 |

**DeepSeek V4.1 Flash 1214 on six B70s.** Weights: `UD-IQ2_XXS` with MXFP8 Engram. Draft: DSpark Q8_0 (depth 5). Full 16-bit KV in both modes. [Prefill](results/deepseek41-wave49.md) · [Decode](results/deepseek41-wave33.md)

| Test | Lossless | Balanced |
| --- | ---: | ---: |
| Prefill, 2K prompt | 476.9 | 2,580.5 |
| Prefill, 8K prompt | 645.8 | 3,485.0 |
| Decode with draft, code | 62.9 | 93.1 |
| Decode with draft, math | 89.6 | 141.2 |
| Decode with draft, prose | 56.3 | 87.0 |

In Lossless mode, the first token of a 2K prompt took `4.29 s`. Also in v2.8+: Muse Glimmer 1.5 `UD-Q4_K_XL` 4-bit KV Balanced read a 262K prompt at [909.4 tok/s](results/muse-glimmer-1x-wave2au.md); LFM2.5 24B-A2B with DSpark (`B70_LFM3_DSPARK_PMIN=0.35` in `bin/arcane`) wrote [165.5 tok/s](results/lfm25-dspark-wave67.md) on 2K prompts vs `143.9` without (slower on 16K: `59.4` vs `88.7`; personal research license).

<a id="code-swarm-charts"></a>

### Six cards, many requests at once

| Model and layout | Requests at once | Lossless | Balanced (lossy) | Test |
| --- | ---: | ---: | ---: | --- |
| Qwen4 XeBit4, six one-card copies, shared 2K prompt | 192 | — | **4,015.1** | [Report](results/code-swarm-wave25s.md) |
| Qwen4 XeBit4, six copies, shared 2K prompt, DFlash-2 | 48 | **1,203.9** | — | [Report](results/code-swarm-wave25h.md) |
| Qwen4 XeBit4, six copies, different prompts, DFlash-2 | 48 | — | **1,879.6** | [Report](results/qwen4-wave42.md) |
| Qwen4 UD-Q4_K_XL, six copies, different prompts, DFlash-2 | 48 | — | **1,752.7** | [Report](results/qwen4-wave42.md) |
| DeepSeek V4.1 Flash 1214 UD-IQ2_XXS, 1 copy, 4-bit KV | 128 | — | **1,205 to 1,248.6** | [Report](results/deepseek41-wave38.md) |

*(v2.11 6× TP1 pure-AST verified goodput leaderboard peaked at **`5,192.71 tok/s`** on `Qwen4-35B-A3B-XeBit4` + DBlaze-V4 — see [`arcane-v2.11-universal.md`](docs/release-notes/arcane-v2.11-universal.md).)*

### DeepSeek V4.1 Flash 1214 on one to six cards

With fewer than six cards, experts spill to system RAM and NVMe, lowering speed. `UD-IQ2_XXS`, one user, warmed up:

| B70 cards | 6 | 5 | 4 | 3 | 2 | 1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Lossless, tokens/s | 67.8 | 59.0 | 54.2 | 21.9 | 9.25 | 3.91 (code only) |
| Balanced (lossy), tokens/s | 107.5 | 83.2 | 66.4 | 23.8 | 9.36 | — |

[Two, four and six cards (JSON)](docs/release-notes/arcane-v2.2v-deepseek41-offload-velocity-receipts.json) · [One, three and five cards (JSON)](docs/release-notes/arcane-v2.2w-deepseek41-stage3-formats-ep135-asym-503-508-receipts.json) · [UD-Q3_K_XL 4×/6× (JSON)](docs/release-notes/arcane-v2.3a-deepseek41-1214-ud-q3-k-xl-live-6x-4x-receipts.json) · [GSQ-RCO-IQ2_XXS 6× (JSON)](docs/release-notes/arcane-v2.1n-deepseek41-1214-q5k-dual-shexp-v6-video-nostdin-receipts.json)

### Longer windows, Windows Xe-LPG & pictures

**Longer DeepSeek windows (v2.6, Balanced lossy, `--spec 0 --kv fp4` = 890 B/tok, 3.60× smaller):** 256K window (65,584-tok prompt): `3,030.3` PF / `29.19` dec / `4.95 GiB` free per card · 512K (32,816-tok): `2,958.6` / `25.98` / `4.89 GiB` · 1M (16,432-tok): `2,765.6` / `30.02` / `4.71 GiB`. [v2.6 notes](docs/release-notes/arcane-v2.6-universal.md) · [Six-card report](results/deepseek41-wave38.md)

**Windows integrated graphics (Core Ultra 7 265K, experimental source build):** [test notes](arcane/tests/xe_lpg_265k/README.md) · [32K Qwen4 note](notes/windows-xe-lpg/2026-12-27-qwen4-32k.md) (`~18 min` to read 32,760 tokens; 1 of 29 CPU checks differed) · [checkpoint explorer](https://mlbottleneck.com/checkpoints.html#desktop).

**Long prompts (Muse Glimmer 1.5 UD-Q5_K_XL, 1× B70, no draft; Balanced uses Q8_0 KV):** 8K `784.3/23.8` LL vs `1,953.6/24.7` Bal · 32K `743.4/21.7` LL vs `1,784.2/24.1` Bal · 131K `599.9/16.0` LL vs `1,305.1/23.0` Bal · 262K `469.5/12.1` LL vs `962.0/19.0` Bal. [All sizes](results/muse-glimmer-1x-3quant-scorecard.md) · [131K](results/muse-glimmer-1x-wave2ao.md)

**Pictures (ms to first word, Lossless, [benchmark](notes/2026-12-20-multi-model-vision-benchmark.md)):** Qwen4 XeBit4 (2×): `144 ms` 512² / `872 ms` 1080p · LFM2-VL 1.6B (1×): `227` / `511 ms` · Inkling-2-Mini (1×): `277` / `1,314 ms` · Qwen3.8 27B (1×): `1,041` / `6,332 ms`.

</details>

### Glimmer 1.5 and DeepSeek Flash 1214 on 12 tasks

<a id="glimmer-15-and-deepseek-flash-1214"></a>

**Source build · <!-- ARCANE_LIVE_DATA:START /native/date_utc -->2026-12-20<!-- ARCANE_LIVE_DATA:END --> UTC.** One chat at a time on 32 GiB B70s in Lossless mode on the same [12 tasks (JSON)](repro/gemma4-26b-a4b-q8-b70/realistic-suite-v1.json).

<details>
<summary>Show the 12-task Lossless results & settings</summary>

<!-- ARCANE_LIVE_DATA:START native -->
| Model and weights | B70s | Read 512 | First token | Target only | 1st 100 | Full reply | Gain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [Muse Glimmer 1.5 30B · INT4 Q4_K](data/2026-12-20-glimmer-lossless/muse_1_suite.json) | 1 | [488.1](data/2026-12-20-glimmer-lossless/muse_1_quality.json) | 1,049 ms | 31.54 | 63.19 | 48.51 | +100.4% |
| [Muse Glimmer 1.5 30B · INT4 Q4_K](data/2026-12-20-glimmer-lossless/muse_2_suite.json) | 2 | [719.0](data/2026-12-20-glimmer-lossless/muse_2_quality.json) | 712 ms | 48.45 | 100.28 | 76.89 | +107.0% |
| [Muse Glimmer 1.5 30B · INT4 Q4_K](data/2026-12-20-glimmer-lossless/muse_4_suite.json) | 4 | [901.7](data/2026-12-20-glimmer-lossless/muse_4_quality.json) | 568 ms | 66.36 | 131.92 | 101.94 | +98.8% |
| [DeepSeek V4.1 Flash 1214 · UD-IQ2_XXS](data/2026-12-19-arcane-lossless/iq2_6_suite.json) | 6 | [234.9](data/2026-12-19-arcane-lossless/iq2_6_quality.json) | 2,180 ms | 32.26 | 48.55 | 45.91 | +50.5% |
<!-- ARCANE_LIVE_DATA:END -->

Greedy decoding, FP16 KV, no prompt reuse. Glimmer used low reasoning effort + DFlash-2 depth 3 (re-run Dec 20, token-identical to Dec 19); DeepSeek used chat mode without thinking, DSpark depth 5, and MXFP8 Engram (Dec 19). Lossless runs that stream DeepSeek experts from RAM/NVMe are [held](results/2026-12-19-glimmer-deepseek.md#checks). [Commands and full results](results/2026-12-19-glimmer-deepseek.md) · [What made it faster](results/2026-12-19-glimmer-deepseek.md#what-the-optimizations-changed)

</details>

### Speeds for every model

<details>
<summary>Show the full table: one chat, tokens per second</summary>

Where prefill has two numbers, they are Lossless / Balanced. Every row has its own prompts, so rows do not rank models against each other.

| Model | Weights and draft | B70 cards | Prefill | Lossless decode | Balanced decode (lossy) | Test |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| Ajax-9B *(PewDiePie)* | Q4_K_M + auto `role="lora"` (`:1.0`), Linux | 1 | — | 61.17 (`84.08` base) | — | [Dec 31, 1× B70](results/ajax9b-gguf-lora-steve-b70s.md) |
| Agent-Venus-35BA3B | Q4_K_M, Win11 `R10B`/`R10C` Wave 5 | 1 | 1,926.8 / 2,851.5 (`q8` Bal 8K) | 152.92 (8K) / 152.16 (64K ctx) (`261.82` wide-4) | 144.73 (`q8` 8K) / 146.20 (`q8` 64K ctx) | [Win11 R10B/R10C](results/windows-b70-wave5-r10b-agnes-venus-ajax.md) |
| Agent-Venus-35BA3B | IQ2_XS, Linux | 1 | 223.0 | 110.64 | — | [Phase 4C](results/hybrid-phase4c-p2p2-qual1537-venus-agnes-b70-turind8.md) |
| Agnes-3.1-Flash | Q4_K_M, Win11 `R10B`/`R10C` Wave 5 | 1 | 2,968.8 / 5,672.2 (`q8` Bal 8K) | 196.69 (8K) / 197.00 (64K ctx) (`260.95` wide-4) | 197.02 (`f16` 8K) / 197.63 (`q8` 64K ctx) | [Win11 R10B/R10C](results/windows-b70-wave5-r10b-agnes-venus-ajax.md) |
| Agnes-3.1-Flash | IQ2_S + MTP=2, Linux | 1 | 319.9 | 150.97 (`79.2%` acc) | — | [Phase 4C](results/hybrid-phase4c-p2p2-qual1537-venus-agnes-b70-turind8.md) |
| Mistral 5 Nano (NemoChonk 95B) | UD-Q4_K_XL + MTP, `PREWARM=ram` | 1 | 22–31 (short) | 68.68 (`warm_os` 33.56–33.96) | — | [Wave NC7](results/nemochonk-1x-wave7.md) |
| Mistral 5 Nano (NemoChonk 95B) | UD-Q4_K_XL, EP4 VRAM-resident | 4 | 364.41 (code) | 120.72 (code) | — | [EP2/EP4](results/nemochonk-2x-4x-vram-ep-steve-b70s.md) |
| Qwen4 35B-A3B | XeBit4 + DFlash-2 | 1 | 12,543.2 Balanced (4K) | 267.3 | — | [Six prompts, Dec 28](results/wave63-minimax-vae-bf16-dblaze-v4.md) |
| Qwen4 35B-A3B | XeBit4 + DFlash-2 | 2 | — | 372.8 | — | [Data (JSON)](docs/release-notes/arcane-v2.0b-gqa-splitk-minv-gemma4-mtp259-qwen4-373-tok405-receipts.json) |
| Qwen4 35B-A3B | XeBit4 + DFlash-2 | 4 | — | 428.8 | — | [Six prompts, Dec 28](results/wave63-minimax-vae-bf16-dblaze-v4.md) |
| Qwen4 35B-A3B | UD-Q4_K_XL + DFlash-2 | 1 | 12,034.7 Balanced (4K) | 224.2 | — | [Six prompts, Dec 28](results/wave63-minimax-vae-bf16-dblaze-v4.md) |
| Qwen4 35B-A3B | GSQ-RCO-IQ3_S + DFlash-2 | 1 / 2 | — | 219.9 / 293.8 | — | [Data (JSON)](docs/release-notes/arcane-v2.0a-iq3s-moe-ssn426-receipts.json) |
| Muse Glimmer 1.5 30B | UD-Q5_K_XL / UD-Q4_K_XL / IQ3_XXS + DFlash-2 | 1 | 784.3/1,953.6\* · 734.5/1,775.5\* · 233.1/652.1\* (8K) | 55.5 · 63.5 · 64.5 | 128.6 · 168.1 · 141.9 | [12 prompts, Dec 27](results/muse-glimmer-1x-3quant-scorecard.md) |
| Muse Glimmer 1.5 30B | INT4 Q4_K + DFlash-2 | 1 / 2 / 4 | — | 64.0 / 100.3 / 129.3 | 96.6 / 156.4 / 200.0 | [Four prompts, Dec 21](https://github.com/steveseguin/b70-optimization-lab/blob/4eb4c04265868897001059550d55691e0272e7ad/CURRENT.md#L1273-L1291) |
| DeepSeek V4.1 Flash 1214 | UD-IQ2_XXS + DSpark | 6 | 645.8 / 3,485.0 (8K) | 69.0 | 103.4 | [Four prompts, Dec 26](results/deepseek41-wave33.md) |
| Inkling-2-Mini | UD-IQ4_XS + DFlash-2 | 1 / 4 | — | 157.3 / 249.6 | 171.9 / — | [One prompt, Dec 22](results/code-swarm-wave26b.md) |
| LFM2.5 24B-A2B | Q8_0 + DSpark | 1 | 706.7 / 706.6 (2K) | 165.5 | 152.3 | [Five prompts, Dec 29](results/lfm25-dspark-wave67.md) |
| MiniCPM-o 5.5 | Q4_K_M, text only, no draft | 1 | 2,893.7 / 3,815.9 (8K) | 135.2 | 137.6 | [Stage 3C, Dec 30](results/minicpmo55-stage3c-abba.md) |
| LFM2.5 2.6B | Q8_0, no draft | 1 | 3,413.2 / 3,864.7 (2K) | 128.7 | 131.9 | [One prompt, Dec 28](results/lfm25-1x-wave2.md) |
| LFM3 1.7B | NVFP4, no draft | 1 | 6,911.5 / 6,929.0 (1K) | 112.4 | 110.5 | [Data (JSON)](docs/release-notes/arcane-v2.2p-lfm3-rope-reuse-214-qwen4-mtp-preflight-209-iq3-nogo-373-receipts.json) |
| LFM2-VL 1.6B | Q8_0, table picture | 1 | — | 218.5 | — | [Dec 20](notes/2026-12-20-multi-model-vision-benchmark.md) |
| Gemma 4 26B-A4B | UD-Q8_K_XL + MTP | 1 / 2 | — | 160.5 / 220.5 | — | [Data (JSON)](docs/release-notes/arcane-v2.0f-gemma4-softcap-argmax-240-receipts.json) |
| Qwen3.8 27B | Q4_K_M + MTP | 1 | — | 50.5 | 67.9 | [v2.8](results/ikc-phase0c-wave71.md) |
| GLM-4.7-Flash 30B-A3B | UD-Q4_K_XL, no draft | 1 | — | 100.0 | 100.3 | [v2.8](results/ikc-phase0c-wave71.md) |
| MiniCPM5 2B | Q4_K_M, no draft | 1 | — | 179.0 | 173.2 | [v2.8](results/ikc-phase0c-wave71.md) |
| DeepSeek-Coder-V2-Lite | Q4_K_M, no draft | 1 / 2 | — | 146.5 / 166.9 | — | [Data (JSON)](docs/release-notes/arcane-v2.2f-deepseek41-1214-q8-dual-qkv-0ulp-q6k-wqb-mt16-receipts.json) |

\* Uses 8-bit KV with extra engine settings listed in the linked report.

</details>

## Build and contribute

Start with [CPU-only tests](CONTRIBUTING.md#cpu-only-checks) (Python 3, Git, C++20 compiler). For GPU engine work with Intel oneAPI installed:

```bash
source /opt/intel/oneapi/setvars.sh
bash arcane/scripts/build_dev.sh  # portable spir64 for quick iteration
B70_REUSE_OBJ=1 bash arcane/scripts/build.sh arcane/build/b70_engine  # B70 AOT validation
```

The **nine translation units** (8 model TUs including `nemochonk_tu.cpp` + `tools/b70_engine.cpp`, verified in [`arcane/scripts/build.sh`](arcane/scripts/build.sh)) let the B70 build reuse unchanged model code. See [Contributing](CONTRIBUTING.md#develop-arcane) and [use your build with `b70`](arcane/README.md#use-your-build-with-b70).

<details>
<summary>Check individual features against development builds</summary>

| Feature | What the lab checked |
| --- | --- |
| Multi-card communication | [Qwen4 and Inkling (JSON)](docs/release-notes/arcane-v1.6x-qwen4-ink-p2p-receipts.json) · [Qwen3.8 and Ornith (JSON)](docs/release-notes/arcane-v1.6t-p2p-push-receipts.json) |
| Shared experts | [Qwen3.5 family (JSON)](docs/release-notes/arcane-v1.6u-shexp-vit-fp16-receipts.json) · [Inkling (JSON)](docs/release-notes/arcane-v1.6v-xebit4-ink-dpas-receipts.json) |
| Attention and drafting | [GLM-4.7-Flash (JSON)](docs/release-notes/arcane-v1.6z-flashmla-multimodal-ux-receipts.json) · [Bonsai (JSON)](docs/release-notes/arcane-v1.6w-mla-bonsai-receipts.json) |
| Cache and worker state | [Mode switches & slot reuse (JSON)](docs/release-notes/arcane-v1.6y-ptq1-xmx-serving-receipts.json) · [Qwen4 prefix restoration (JSON)](docs/release-notes/arcane-v1.7a-7tu-gpumtp-k18-shortconv-receipts.json) |

[Experiment tracker](notes/2026-12-06-master-tracker-and-north-star.md) · [Evidence by feature](arcane/ARCHITECTURE.md#evidence-by-feature)

</details>

## How Arcane uses Xe2

![The b70 CLI, HTTP APIs and worker pipe reach one ModelGraph engine and shared Xe2 kernels. Features include peer transfers, virtual KV memory, prefix snapshots and media.](docs/assets/arcane-architecture-overview.svg)

The [Python server](arcane/serve/universal_server.py) schedules requests, serves `/v1/doctor`, `/v1/fit`, and [`connect_exporters.py`](arcane/serve/connect_exporters.py), and talks to each worker over a [line-oriented pipe](arcane/ARCHITECTURE.md#worker-pipe-protocol).

| Feature | What happens |
| --- | --- |
| [Peer-to-peer transfers](arcane/include/runtime/tp_p2p_hc_fused.hpp) | Level Zero lets multi-card setups read peer memory over PCIe; host staging is the fallback. |
| [Paged KV cache](arcane/include/runtime/xe2_vmm_kv.hpp) | Virtual addresses reserve up front; physical 2 MiB pages map on demand (circular SWA ring saves `3.42 GiB` at `12×4K` on Gemma-4). |
| [Split-K GQA](arcane/include/kernels/attention/xe2_gqa_splitk.hpp) | Splits KV attention across workgroups on long-context and multi-slot decode paths (incl. wrapped-ring split-K for Gemma-4). |
| [Host prefix cache](arcane/README.md#qwen4-prefix-reuse-over-http) | Restores matching prefixes from host RAM; counted separately from fresh prompt reading. |
| [Images](arcane/include/kernels/dpas/xe2_vit_ops.hpp), [video (JSON)](docs/release-notes/arcane-v1.6q-video-receipts.json) & [speech (JSON)](docs/release-notes/arcane-v1.6r-preproc-audio-receipts.json) | Encodes images, ordered frames, live 1080p MiniCPM-o 5.5 video, and ASR/TTS helpers. |

## Find your way around

[Full directory map](DIRECTORY_MAP.md) · [Documentation index](docs/README.md) · [b70 commands](cli/README.md)

![Repository layout with the Arcane source tree expanded alongside the CLI, tools, documentation and lab records](docs/assets/arcane-repo-layout.svg)

| Goal | Start here |
| --- | --- |
| Run a model | [FAQ](docs/faq.md) · [Model packages](packages/README.md#model-packages) · [Reproduction guides](repro/README.md) |
| Build or extend Arcane | [Architecture](arcane/ARCHITECTURE.md) · [Build script](arcane/scripts/build.sh) · [Kernels](arcane/include/kernels/) · [CLI](cli/README.md) |
| Verify a result | [Results](results/README.md) · [Model effort index](docs/model-effort-index.md) · [Patches](patches/README.md) · [Docs](docs/README.md) |
| Work on an experiment | [Current handoff](CURRENT.md) · [Working rules](AGENTS.md) · [Experiments](experiments/README.md) · [Optimization guide](docs/model-optimization-guide.md) |
| Suggest a model or technique | [Intake queue](model-intake/README.md) · [Ideas](suggestions/README.md) · [External repos](suggestions/findings/sources.md#b70-arc-and-xpu-repository-directory) |
| Use the data | [Package catalog JSON](packages/catalog.json) · [Guide classifications JSON](repro/guide-catalog.json) |

<details>
<summary>Earlier releases, result packets and other lab runtimes</summary>

- **Arcane** · [v2.11 release](docs/release-notes/arcane-v2.11-universal.md) · [v1.6 release](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v1.6-universal) · [v1.5 release](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v1.5-universal) · [v1.2 chart](docs/assets/arcane-v1.2-b70-qwen4-chart.png) · [Earlier Xe engine](experiments/own-xpu-runtime/engine/)
- **Qwen4 LocalMaxxing** · [4× XeBit4 (JSON)](data/localmaxxing-qwen4-35b-a3b-xebit4-b70-4x-tp4-v11-20261207.json) · [4× UD-Q4_K_XL (JSON)](data/localmaxxing-qwen4-35b-a3b-ud-q4kxl-b70-4x-tp4-v11-20261207.json)
- **Inkling-2-Mini** · [Quickstart](archive/own-xpu-runtime-legacy/inkling2/QUICKSTART.md) · [Recipe](repro/inkling-2-mini-iq4xs-ownrt-b70/README.md) · [Scoreboard](archive/own-xpu-runtime-legacy/inkling2/SCOREBOARD.md) · [Negative results](archive/own-xpu-runtime-legacy/inkling2/DO-NOT-REPEAT.md)
- **Other text benchmarks** · [Qwen3.5 4B W4A16](repro/qwen35-4b-w4a16-b70/README.md) · [Qwen3.8 27B INT4](repro/qwen38-27b-autoround-int4-b70/README.md) · [Flash-Next startup](archive/own-xpu-runtime-legacy/research/aot-tp-2026-10-31/RESULT.md) · [Gemma 4 26B Q8](repro/gemma4-26b-a4b-q8-b70-125tps-20260701/README.md)
- **DeepSeek V4.1 Flash** · [Six-card run](archive/own-xpu-runtime-legacy/data/dsv41-bringup-20261109/round19-serve/t135-summary.txt) · [Server](https://github.com/steveseguin/deepseek-v4.1-flash-b70)
- **Video generation** · [LTX 2.5](repro/ltx25-continuation-stream-b70-145f-20261010/README.md) · [MiniMax-H3](repro/minimax-h3-pruned-bf16-tp2-b70-20261004/README.md)

</details>

## Community

Steve Seguin maintains this independent community lab. Reruns on other Intel GPUs (especially **B580 / Pro B50 / Pro B60 / B65 Super**), patches, and failed experiments are welcome — run our zero-PII [`contrib_kit.ps1`](tools/contrib_kit.ps1) helper ([guide](https://neural.download/learn/intel-b580-b50-b60-testing.html)) or include GPU count, model/quant, runtime version, exact command, and comparison baseline.

[How to contribute](CONTRIBUTING.md) · [Contributors and their work](community/README.md#runnable-contribution-index) · [Field reports](community/README.md#field-report-index) · [Community build photos](docs/community-results.md#build-photos)

<details>
<summary>Inside the lab’s four-card B70 host</summary>

<img width="460" alt="Four Intel Arc Pro B70 cards installed in the lab host" src="https://github.com/user-attachments/assets/e6ce5633-17ff-4a73-924d-31dcbc913ede" />

</details>

[License](LICENSE) · [Experimental use](DISCLAIMER.md)
