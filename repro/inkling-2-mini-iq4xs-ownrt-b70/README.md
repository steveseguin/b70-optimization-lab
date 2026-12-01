# Inkling-2-Mini UD-IQ4_XS: Own Xe Runtime on One Intel Arc Pro B70

**Candidate · expert lab replay · lossless bit-exact Xe2 SYCL/ESIMD/XMX engine · OpenAI-compatible HTTP server.**

> **New user? Start with the full step-by-step guide:** [`experiments/own-xpu-runtime/inkling2/QUICKSTART.md`](../../experiments/own-xpu-runtime/inkling2/QUICKSTART.md) (download weights, build `ink_run` & `ink_run_multi`, run 1×/2×/6× B70 CLI & OpenAI HTTP server, concurrency × context matrices).

This recipe builds and runs our standalone C++/SYCL/ESIMD/XMX runtime ([`experiments/own-xpu-runtime/inkling2/`](../../experiments/own-xpu-runtime/inkling2/)) for Unsloth's `UD-IQ4_XS` quantization of Thinking Machines' **Inkling-2-Mini** (26.2B MoE, 5.4B active/token, looped middle layers, up to 530K context on one 32 GiB B70, **live 1M context on `2× B70` (`INK_TP2`)**, **live 2M context on `4× B70` (`INK_TP4`)**, and lossless wide concurrency up to `c=32/card` at **663.32 tok/s**, `c=64` on 2×B70 DP scaling to `~1,327 tok/s`, or `c=32 @ 32K` / `1,048,576` KV positions across `2× B70`), with optional lossless **DFlash2** (Mega-Win #51, `2511afcb8e`, `−148.6 MB` VRAM, `kvx=3.85e-6`) or **DSpark Q8_0** speculative decoding (`INK_DRAFT=<gguf> INK_SPEC=7`, auto-detected).

## Lab Measurements, December 1, 2026 (Mega-Win #51: `ink_run` `2511afcb8e` + `ink_run_multi` `586f898204`)

The production binaries use commits **`2511afcb8e` (`ink_run`, Mega-Win #51)** — combining four 0-ULP decode levers (**Win #51A** `INK_XSMALL3_SLM=1` branch-split half-SLM `XSmall3SlmGu` `9,216→4,608 B` / `98.4%` occ + `slm_max_tiles` `64→36` on TP=4, **Win #50B-v2** `INK_XWO_G2=1` `G2` K-group folded `XWoG2M1`/`XWoG2M28`/`XDenseG2M28`, **Win #51B** `INK_OUT_Q6=1` `OutQ6StreamK<2..5>`, and **Win #51D** `INK_ROUTER_KS5=1` `RouterKSplitKernel<2..7>`) on top of Wins #34–#50A (`16→16` spills / `ZERO_CANDIDATE_SPILLS`, `15/15 check-exact.sh`, `152/152` Codex audits [`#141b, #142c, #143b, #144b, #145b VERDICT: APPROVED`], `ZERO_GPU_FAULTS`, installed `ink_run` SHA-256 `208af124e6ef6f34bbff6a3ee9b69fc3c12c2037f859711f3e70c58465bb9bd1`, `server.py` Win #48 SHA-256 `b7dd2a150567ed634578835474704fa172be72b282f1ae1e57272be0d837aeb7`) — and **`586f898204` (`ink_run_multi`, Win #43)** (`16→16` spills / `0` new spills, `25/25` oracle `IDENTICAL`, installed SHA-256 `1b03b1665edfe7007e851108423d36e2a9c8b80d5ee44d317024a157d0d44cd6`). The package still needs a clean-host rebuild and independent output verification. [Publication manifest](publication-manifest.json)

### Eight-Server Cold 12-Prompt OpenAI Suite (`cached_tokens == 0`, 512-Token Cap, 0 GPU Faults)

| Mode | Fresh Server 1 | Fresh Server 2 | Uncached Reading Probe (1,933 tok / wall TTFT) |
|---|---:|---:|---:|
| **Plain (1× B70, Win #35)** | **103.67 tok/s** (c0, 1–100 class med; 102.84 full) | **102.94 tok/s** (c2, 1–100 class med; 102.30 full) | **1,690.8 tok/s** (1,729.0 engine, TTFT 1.143 s) |
| **DSpark `INK_SPEC=7` (1× B70, Win #35)** | **138.59 tok/s** (c1, 1–100 class med; 122.73 full) | **141.44 tok/s** (c3, 1–100 class med; 125.10 full) | **1,584.0 tok/s** (1,596.2 engine, TTFT 1.220 s) |
| **DFlash2 `INK_SPEC=7` (1× B70, Mega-Win #51)** | **175.35 tok/s** (c1; `177.17` med100, `143.13` full, `134.12` wall, `230.2 ms` TTFT, **`6.33 s` boot**) | **179.42 tok/s** (c3 **NEW ALL-TIME 1×B70 RECORD**; `+73.1%` vs Plain; `181.61` med100, `146.91` full, `137.51` wall, **`6.18 s` boot**) | — |
| **DFlash2 `INK_TP2=0,1` (2× B70 TP=2, Mega-Win #51)** | **213.15 tok/s** (c0+c1 **NEW TP=2 RECORD**; `215.65` med100, `169.82` full, `159.98` wall, `171.1 ms` TTFT, **`7.73 s` boot**) | — | — |
| **DFlash2 `INK_TP4=0,1,2,3` (4× B70 TP=4, Mega-Win #51)** | **246.82 tok/s** (c0–c3 **NEW ALL-TIME RECORD**; `246.01` med100, `189.35` full, `178.75` wall, **`140.5 ms` TTFT**, `10.05 s` boot, `0.0%` idle CPU) | — | — |

### Verified LocalMaxxing Submissions (`lmx v0.1.69`, `status: APPROVED`, `verifiedRun: true`, `39/39`)

- **4× B70 TP=4 Mega-Win #51 DFlash2 (`code-v1`, 1024t, `2511afcb8e`):** **`254.5 tok/s`** out (**ALL-TIME `code-v1` 1024t RECORD `+22.7` vs Win #48!**, `297.8` total, `1,023.9` pref, `236.6 ms` TTFT) — ID `cmx4ltgw70034qp01ws33ofy6`
- **4× B70 TP=4 Mega-Win #51 DFlash2 (`reasoning-v1`, 1024t, `2511afcb8e`):** **`1,142.7` prefill (ALL-TIME PREFILL RECORD!) / `257.28 ms` TTFT (ALL-TIME TTFT RECORD!)**, `265.0` out (`320.9` total) — ID `cmx4lt3c90031qp015mtcicl8`
- **2× B70 TP=2 Mega-Win #51 DFlash2 (`code-v1`, 1024t, `2511afcb8e`):** **`249.0 tok/s`** out (**NEW TP=2 RECORD `+26.8` vs Win #47!**, `288.8` total, `881.7` pref, `274.49 ms` TTFT) — ID `cmx4lrk9p002xqp01d4li4rie`
- **2× B70 TP=2 Mega-Win #51 DFlash2 (`reasoning-v1`, 1024t, `2511afcb8e`):** **`243.4 tok/s`** out (**NEW TP=2 RECORD `+8.0` vs Win #47!**, `293.3` total, `1,014.7` pref, `291.71 ms` TTFT) — ID `cmx4lr5t0002uqp01fimf2tf3`
- **1× B70 (c3) Mega-Win #51 DFlash2 (`reasoning-v1`, 1024t, `2511afcb8e`):** `191.6` out (`230.5` total, `786.3` pref, `372.19 ms` TTFT) — ID `cmx4lvos00037qp01ys941b6h`
- **1× B70 (c1) Mega-Win #51 DFlash2 (`reasoning-v1`, 1024t, `2511afcb8e`):** `187.8` out (`226.3` total, `778.8` pref, `378.30 ms` TTFT) — ID `cmx4loxh6002nqp01dub0vds3`
- **1× B70 (c1) Mega-Win #51 DFlash2 (`code-v1`, 1024t, `2511afcb8e`):** `168.2` out (`196.4` total, `677.9` pref, `356.69 ms` TTFT) — ID `cmx4lph31002qqp01w3xa1jwx`
- **4× B70 TP=4 Win #49+#50A DFlash2 (`reasoning-v1`, 1024t, `5c14b86669`):** `1,137.8` prefill / `257.51 ms` TTFT, `261.3` out (`tokSTotal 315.6`) — ID `cmx4g54q0001bqp01x92rtm6l`
- **4× B70 TP=4 Win #49+#50A DFlash2 (`code-v1`, 1024t, `5c14b86669`):** **`1,028.8` prefill (ALL-TIME CODE PREFILL RECORD!) / `236.59 ms` TTFT**, `224.2` out (`tokSTotal 264.4`) — ID `cmx4g5ixg001eqp01ez3v0mno`
- **2× B70 TP=2 Win #49+#50A DFlash2 (`reasoning-v1`, 1024t, `5c14b86669`):** `234.6` out (`1,005.8` prefill, `292.52 ms` TTFT) — ID `cmx4g3ach0014qp01ga5tsz4h`
- **2× B70 TP=2 Win #49+#50A DFlash2 (`code-v1`, 1024t, `5c14b86669`):** `206.4` out (`889.5` prefill, `272.06 ms` TTFT) — ID `cmx4g3pwh0017qp01p4pzsxve`
- **1× B70 Win #49+#50A DFlash2 (`reasoning-v1`, 1024t, `5c14b86669`):** `185.5` out (`773.6` prefill, `378.85 ms` TTFT) — ID `cmx4g1a5h000xqp014gf8agol`
- **1× B70 Win #49+#50A DFlash2 (`code-v1`, 1024t, `5c14b86669`):** `189.0` out (`670.4` prefill, `358.93 ms` TTFT) — ID `cmx4g1rsq0010qp01y5gjp9c6`
- **4× B70 TP=4 Win #48 DFlash2 (`reasoning-v1`, 1024t, `ad89ab4faf`):** **`270.7 tok/s`** out (**ALL-TIME 1024t DECODE RECORD**, `+15.0%` vs Win #47 TP=2 `235.4`, `+36.9%` vs `1×B70` `197.7`, `tokSTotal 325.0`, `1,038.8` prefill, `283.99 ms` TTFT) — ID `cmx48hqlv00jhll01j9e872sv`
- **4× B70 TP=4 Win #48 DFlash2 (`code-v1`, 1024t, `ad89ab4faf`):** **`231.8 tok/s`** out (`tokSTotal 272.1`, `975.5` prefill, `246.84 ms` TTFT) — ID `cmx48i4xb00jkll013jl3g61y`
- **4× B70 TP=4 Win #48 DFlash2 (`code-v1`, 256t, `ad89ab4faf`):** **`326.3 tok/s`** out (**ALL-TIME 256t RECORD**, `tokSTotal 482.8`, `973.1` prefill, `247.66 ms` TTFT) — ID `cmx48g10c00ikll01itfjs9ri`
- **4× B70 TP=4 Win #48 DFlash2 (`reasoning-v1`, 256t, `ad89ab4faf`):** **`316.5 tok/s`** out (`tokSTotal 506.7`, `1,047.9` prefill, `281.52 ms` TTFT) — ID `cmx48fw5200ihll0134m2m3l4`
- **2× B70 TP=2 Win #47 DFlash2 (`reasoning-v1`, 1024t, `10490d6e6b`):** **`235.4 tok/s`** out (peak `237.5`, `tokSTotal 284.7`, `1,003.6` prefill, `292.9 ms` TTFT) — ID `cmx450whv00cpll01km2q2qtj`
- **2× B70 TP=2 Win #47 DFlash2 (`code-v1`, 1024t, `10490d6e6b`):** **`222.2 tok/s`** out (peak `239.0`, `tokSTotal 259.4`, `272.2 ms` TTFT) — ID `cmx451cbe00csll01qdeefo2f`
- **2× B70 TP=2 Win #46 DFlash2 (`reasoning-v1`, 1024t, `848861227e`):** **`227.1 tok/s`** out — ID `cmx42glxp00b2ll019qha9ljp`
- **2× B70 TP=2 Win #46 DFlash2 (`code-v1`, 1024t, `848861227e`):** **`211.4 tok/s`** out — ID `cmx42h1iy00b5ll01y11rjobg`
- **2× B70 TP=2 Win #45 DFlash2 (`code-v1`, 1024t, `c2b0520c2a`):** **`225.1 tok/s`** out (peak `246.2`) — ID `cmx3zmwtr004wll01vpznbhue`
- **2× B70 TP=2 Win #45 DFlash2 (`reasoning-v1`, 1024t, `c2b0520c2a`):** **`224.7 tok/s`** out (peak `235.1`) — ID `cmx3zmv7f004tll01aulw13m9`
- **1× B70 Win #44 DFlash2 (`reasoning-v1`, 1024t, `d45cfe8a7f`):** **`197.7 tok/s`** out (**`+10.0 tok/s` / `+5.33%` vs Win #39 `187.7`! `107.4%` bandwidth-normalized efficiency vs #1 Blackwell RTX PRO 6000 `552.6` @ `1.8 TB/s`!** `794.3` prefill, `371.41 ms` TTFT) — ID `cmx3vxaw5000tll01qtgp73zm`
- **2× B70 Split (cut 25, 1M) Win #44 DFlash2 (`reasoning-v1`, 1024t, `d45cfe8a7f`):** **`191.7 tok/s`** out (peak `192.5`, `848.8` prefill, `348.75 ms` TTFT) — ID `cmx3vycra000wll01q6xnaxjs`
- **1× B70 Win #44 DFlash2 (`code-v1`, 1024t, `d45cfe8a7f`):** **`189.0 tok/s`** out (peak `191.7`, `682.1` prefill, `354.78 ms` TTFT) — ID `cmx3vwsv4000qll01lnzwjysy`
- **1× B70 Win #44 DFlash2 (`code-v1`, 256t, `d45cfe8a7f`):** **`230.9 tok/s`** out (peak `231.6`, `686.8` prefill, `353.51 ms` TTFT) — ID `cmx3vu4hz000cll01poy2r101`
- **2× B70 Split (cut 25, 1M) Win #44 DFlash2 (`reasoning-v1`, 256t, `d45cfe8a7f`):** **`229.5 tok/s`** out (`854.9` prefill, `347.42 ms` TTFT) — ID `cmx3vux5e000lll014arvm16m`
- **1× B70 Win #44 DFlash2 (`reasoning-v1`, 256t, `d45cfe8a7f`):** **`219.2 tok/s`** out (peak `241.3`, `793.5` prefill, `370.49 ms` TTFT) — ID `cmx3vu9hy000fll0161kzgx5o`
- **2× B70 Split (cut 25, 1M-ctx capable) Win #39 DFlash2 (`reasoning-v1`, 1024t, `0cafe6a303`):** **`191.2 tok/s`** out (`850.5` prefill, `348.0 ms` TTFT) — ID `cmx3hia1o00agny01ze2vupi6`
- **1× B70 Win #39 DFlash2 (`code-v1`, 1024t, `0cafe6a303`):** **`190.2 tok/s`** out (`688.7` prefill, `351.2 ms` TTFT) — ID `cmx3hcy5l007vny019r7jfya3`
- **1× B70 Win #39 DFlash2 (`reasoning-v1`, 1024t, `0cafe6a303`):** **`187.7 tok/s`** out (`791.9` prefill, `371.6 ms` TTFT) — ID `cmx3hdgm80089ny01s63ytlvc`
- **1× B70 Win #36 DFlash2 (`code-v1`, 1024t, `a3518b1dfb`):** **`181.8 tok/s`** out (peak iter `187.9`, `684.6` prefill, `352.0 ms` TTFT, `78.1%` accept, `3.724` meanLen) — ID `cmx39koeq0026ny01slozp0z3`
- **1× B70 Win #36 DFlash2 (`reasoning-v1`, 1024t, `a3518b1dfb`):** **`180.5 tok/s`** out (peak iter `183.7`, `791.7` prefill, `370.4 ms` TTFT, `73.8%` accept, `3.657` meanLen) — ID `cmx39l7ok0029ny01pu7mdteq`
- **2× B70 Split (cut 25, 1M-capable) Win #36 DFlash2 (`reasoning-v1`, 1024t, `a3518b1dfb`):** **`171.6 tok/s`** out (peak iter `178.2`, `845.3` prefill, `348.1 ms` TTFT, `74.6%` accept, `3.531` meanLen) — ID `cmx39lxjr002cny01x32heuru`
- **1× B70 Win #35 DSpark (`code-v1`, 1024t, `53a779e27e`):** **`174.1 tok/s`** out (`700.0` prefill, `343.4 ms` TTFT) — ID `cmx31qg420008ny01gis9m6kb`
- **1× B70 Win #35 DSpark (`reasoning-v1`, 1024t, `53a779e27e`):** **`170.0 tok/s`** out (`802.3` prefill, `367.3 ms` TTFT) — ID `cmx31qgda000bny010obvsj2l`
- **1× B70 Win #35 Plain (`reasoning-v1`, 1024t, `53a779e27e`):** **`100.5 tok/s`** out (`819.3` prefill, `360.1 ms` TTFT) — ID `cmx31qgkc000fny01kv16x3eh`
- **2× B70 Split (cut 25, 1M-capable) Win #35 DSpark (`reasoning-v1`, 1024t, `53a779e27e`):** **`159.7 tok/s`** out (`861.1` prefill, `342.6 ms` TTFT) — ID `cmx31qgrj000jny01nvcwtxmp`

All **6,144 generated tokens** (12 prompts × 512 tokens) matched across all six `1×B70` fresh servers (Plain, DSpark, and Mega-Win #51 DFlash2) bit-for-bit, and opt-in **`2×B70 TP=2` (`INK_TP2`) / `4×B70 TP=4` (`INK_TP4`)** are `0-ULP` batch-invariant (`Plain == DF2 == DSpark == FullLogitStitch`). Direct CLI (`2511afcb8e`, Mega-Win #51: half-SLM tile-tightened `XSmall3SlmGu`, `G2` folded `WO`/`Dense`, `OutQ6StreamK<2..5>`, & `RouterKSplitKernel<2..7>` on top of Win #49 `7.0×` DF2 load & 4-way TP=4 prefill) reaches **304.73 / peak `306.13 tok/s`** on `4×B70 TP=4` DFlash2 (`code 320t`, `M=8` `297.18`, `long3k` `167.68`, `M=1` `102.78`, `9.31 GiB`/card) with **`1,517.3` `3K` / `1,506.2` `36K` / `1,442.0` `100K` tok/s** prefill (`-108 MiB` host RAM), **223.29 tok/s** `haiku` (`7.01 GiB`/card, `23.75 GiB` free), **339.78 tok/s** @ `60K`, **299.95 tok/s** @ `100K` (`8.90 GiB`/card, `22.50 GiB` free), **`13.63 GiB`/card @ `1M`**, and **live `2M` context (`2,097,152` tokens, `22.30 GiB` w/ DF2, `9.10 GiB` free/card, `214.14 tok/s` smoke)**; **`2×B70 TP=2`** reaches **280.78 / peak `281.68 tok/s`** (`code 320t`), **268.55 tok/s** `M=8`, **161.99 tok/s** `long3k`, **196.36 tok/s** @ `100K`, and **live `1M` context**; **`1×B70`** reaches **241.49 tok/s** DFlash2 (`code 320t`, `+2.10%` / `+4.92%` vs Win #48), **225.25 tok/s** `M=8`, **180.07 tok/s** `haiku`, **134.85 tok/s** DF2 / **175.67 tok/s** DSpark (`long 3K`), **`168.0 tok/s` @ `60K`**, **189.90 tok/s** DSpark, **104.28 tok/s** plain (`code 128t`), and **183.7 tok/s** `INK_SEQS=4`. Lossless wide concurrency (`ink_run_multi`, `586f898204`, `INK_SPEC=0`) reaches **662.78 / peak `663.32 tok/s`** (`20.73/u`, `c=32 @ code/2K`; **596.0 tok/s** HTTP SSE `lmx` matrix, `1,633 tok/s` 4K prefill), **492.27 / peak `492.57 tok/s`** (`c=32 @ 3000t/8K RING9=1`), scales to **`~1,327 tok/s`** (`c=64`) on `2× B70 DP`, and reaches **575.1–669.2 tok/s** (`8K`, **2,294 tok/s** 16K prefill) up to **366.21 tok/s** (`c=32 @ 32K`, **1,048,576** concurrent KV positions!) on `2× B70 Split+Wide`. [Server results](../../results/inkling-2-mini-iq4xs-ownrt-b70/README.md) · [Quickstart & Concurrency Matrices](../../experiments/own-xpu-runtime/inkling2/QUICKSTART.md) · [Scoreboard](evidence/scoreboard.md.txt) · [Measurement CSV](evidence/scoreboard.csv)

## Requirements and Model Inputs

- **Hardware:** 1× Intel Arc Pro B70 32 GiB (or 2–6× B70 for DP/split wide concurrency & 1M context), Linux with `xe` kernel driver, ≥15 GiB host RAM.
- **Toolchain:** Intel oneAPI DPC++/C++ Compiler **2026.1** (`icpx -fsycl -fsycl-targets=intel_gpu_bmg_g31`), Level Zero, Python 3.12 with `aiohttp` and `jinja2` for the OpenAI server.
- **Weights** ([`manifests/models.json`](manifests/models.json), revision `45fd08764f2b0bf16b03a5483a80e5c7aaec8772`):

```bash
hf download unsloth/Inkling-2-Mini-GGUF \
  --revision 45fd08764f2b0bf16b03a5483a80e5c7aaec8772 \
  --local-dir /mnt/fast-ai/llm-models/Inkling-2-Mini-GGUF \
  Inkling-2-Mini-UD-IQ4_XS.gguf dspark-Inkling-2-Mini-Q8_0.gguf mmproj-BF16.gguf
```

## Build, Exactness Gate, and Launch

```bash
# 1. Build ink_run (single-card / DSpark / 6c split) and optional ink_run_multi (c=9..32 wide)
experiments/own-xpu-runtime/inkling2/scripts/build.sh ink_run /home/steve/inkling-serve/bin/ink_run
experiments/own-xpu-runtime/inkling2/scripts/build.sh ink_run_multi /home/steve/inkling-serve/bin/ink_run_multi

# 2. Run fast 1-card exactness gate (haiku/code/DSpark/3K logits + journal fault check)
experiments/own-xpu-runtime/inkling2/scripts/check-fast.sh /home/steve/inkling-serve/bin/ink_run 0

# 3. Run full 15-check bit-exactness gate (426/426 tensor dumps, DSpark, 4-seq, vision)
experiments/own-xpu-runtime/inkling2/scripts/check-exact.sh /home/steve/inkling-serve/bin/ink_run

# 4. Launch OpenAI-compatible HTTP server (default port 8001; set seqs_per_card: 16..32 for wide serving)
python3 experiments/own-xpu-runtime/inkling2/serve/server.py

# 5. Reproduce cold uncached 12-prompt realistic suite (set INK_SERVE_SNAP=0 in config engine_env)
python3 scripts/bench-openai-realistic-suite.py \
  --base-url http://127.0.0.1:8001 --model inkling-2-mini-chat --api-mode chat \
  --max-tokens 512 --return-token-ids --require-natural-eos \
  --out /tmp/inkling2-realistic.json
```

## Current Status and Remaining Gates

This package is retained at **`draft` / `candidate` (`lab-replay`)** status in this repository:
- All 15/15 engine exactness checks (`426/426` tensor dumps), `152/152` Codex static audits, `0-ULP` `2×B70 TP=2` & `4×B70 TP=4` `Plain == DF2 == DSpark == FullLogitStitch` checks, 25/25 `bench_c32.py` wide oracle checks (`IDENTICAL` vs frozen Win #19 oracle), **39/39 verified LocalMaxxing runs**, and **8 fresh-server realistic-suite gates** (six `1×B70` servers 12/12 bit-identical incl. Mega-Win #51 `175.35` & `179.42 tok/s` + Mega-Win #51 `2×B70 TP=2` `213.15 tok/s` `7.73 s` boot + Mega-Win #51 `4×B70 TP=4` `246.82 tok/s` `140.5 ms` TTFT `10.05 s` boot `0.0%` idle CPU; `cached_tokens == 0`, 0 GPU faults) passed on the lab host.
- Clean-host OS installation replay, independent full-512 external llama.cpp oracle attestation, and external `neural.download` release publication remain pending owner review.
