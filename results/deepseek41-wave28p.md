# Wave-28P — DeepSeek-V4.1-Flash-1214 Wide `mla_attn_s` **`0-ULP`** Direct-Ring + Gather/Prefetch

- **Date (UTC):** 2026-12-24
- **Model:** `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ2_XXS` (`00001..00005`) + `--ple` `engram-MXFP8.gguf_file` + `dspark-Q8_0.gguf`
- **Binary:** `563cb8fd0db5845be993e1549ac20cc341e10d3710dd6cb40198a8451993055d` (baseline W28N `0a567542caf4...`, `225 MiB`, 1-TU `mla_moe_tu.o` only, `7/8` reused)
- **`.ze_info`:** `images=62`, `kernels=5291 (+5 vs W28N)`, `spills=6 (+0)`, `private_kernels=21 (+0)`, `thread_buffer_kernels=33 (+0)`, `new_or_changed=[]`
- **Flag:** `B70_DSV41_MLA_PREFETCH=1` (default ON; `=0` restores exact Wave-28G/M staged path; **`0 B` extra VRAM**, **no `HostCacheKey` bit needed** — strictly `0-ULP`!)
- **Files:** `arcane/src/models/deepseek41_{mla_int8_fast,graph}.hpp` — zero edits to `arcane/include/**` or `model_factories.hpp`.

## What Shipped (`0-ULP` Bit-Exact)
- **`WideDirectKernel` + `WriteRingFromKvKernel`:** reads `ring_f16` in place and loads the newest `pos` row inline from `kv` (FP32→FP16 RTE), then writes `ring_f16[pos % 128]` afterward — **5 → 2 launches/layer**, eliminating `8.1 MiB/layer` `StageWindowWideEsimdKernel` copies (`552 B` / `272 B` kernel args, 64-bit offsets, `% 64` + 256 GiB span checks, staged fallback on misalignment).
- **Gather + `lsc_prefetch<uint32_t, 64>` (`DIST=1`):** enabled at `M <= 16` and `M == 32` (`M=17..31` uses plain block loads). Strictly predicated on `0 <= id < visible` and KV bytes `[0, 1024)` only (no trailing indexer key prefetch).
- **`RaggedPrefillKernel` honestly untouched:** prefetch (`0.91–0.94×`), gather (`0.93–0.95×`), L1 hints (`0.97–0.99×`), and 2-barrier (`0.84–0.92×`) all lost on Card 4 (diagnosed by Scout `fe7296f0`: SLM-traffic-bound across `2 × H32` WGs → **Wave-28Q**!).

## Card-4 Cold-DRAM ABBA & Audits
- `WideWholeWoaInt8Kernel`: `M=17` **`1.128–1.141×`** (`111–112→98 µs`), `M=24` **`1.104–1.109×`** (`118–119→107–108 µs`), `M=32` **`1.182–1.195×`** (`142–144→120 µs`).
- `WideWholeKernel`: `M=13/16` **`1.527–1.534×`** (`124–126→81–82 µs`), `M=17..32` **`1.31–1.40×`**.
- `wide memcmp`: **`688/688`** (including rings, bad/OOB IDs, NaN/Inf, misaligned fallbacks), `0` Card-4 faults.
- **Dual audits:** **Codex Astra 6.3 `high`** (`0 P0`, fixed P1 offset-before-`uint32_t*`-cast at `:446/:475` + P2 conditional `make_woa()`) & **Carbon Pro `cb1c5db7`** (`GO`, `0/0/5 P2`; folded `find_rings` `M <= 0` + `kSwa` power-of-2 `static_assert`).
- Sequential `-fsyntax-only` (detached with `drop_caches`): `BMG rc=0 (77 s, 0 warnings)`, `Xe-LPG rc=0 (56 s, 0 warnings)`.

## Live `6× B70 EP=6` Verification (`TOTAL_NEW_GPU_FAULTS=0`, `0` WARN, `0` errors)
- **`10/10` exact `0-ULP` parity:** Lossless `4/4` (`code`, `math`, `prose`, `P2048`) + Balanced `6/6` (`code`, `math`, `prose`, `P2048`, `P4096`, `P8192`) across `B70_DSV41_MLA_PREFETCH=0/1`!
- **`C=20` wide coherence:** **`20/20` OK (`bad=[]`)**.
- **`slots=1` Balanced (expected flat):** `canon_mean 94.52→94.59`, `P2048/P4096/P8192 = 1,683.9 / 1,820.5 / 2,104.3`.

### Live `1×6 s32` Code-Swarm A/B (`OFF` vs `ON`, Peak `27.542 GiB`/card)
| Workload | C | `OFF` Out / Steady | `ON` Out / Steady | Gain (Out / Steady) | `ON` PF | Hit % | `ON` Req/min | ITL p50 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | 130.22 / 200.05 | **131.88** / 197.83 | +1.27% / -1.11% | 1,503.9 | 0.0% | 30.91 | 50.02 → **48.07** |
| `independent` | 32 | 156.73 / 251.66 | **157.80 / 257.27** | +0.68% / **+2.23%** | 1,501.7 | 0.0% | 36.98 | 54.77 → **53.33** |
| `shared_prefix` | 16 | 248.96 / 264.45 | **256.64 / 273.07** | **+3.08% / +3.26%** | 6,461.4 | 81.82% | **60.15** | 49.75 → **47.79** |
| `shared_prefix` | 32 | 393.24 / 410.98 | **403.73 / 422.51** | **+2.67% / +2.80%** | **6,488.0** | 83.65% | **95.01** | 53.51 → **52.72** |

- **New ATHs:** **`shared_prefix C=32` broke `400+` agg (`403.73 out`, `422.51 steady`, `95.01 req/min`, `+55.5%` agg & `+51.6%` PF vs W28A!)**.
- **`s32 BLOCK_PROFILE` (`464` chunks, `66,288` tok):** `mla_attn_s` **`8.086 → 7.805 s` (`-281 ms`, `-3.47%`)**, forward **`55.436 → 55.076 s` (`-360 ms`)**. `ep_profile`: `router_d2h=1.512s, pre_wait=0.273s, dispatch_enq=5.564s, experts_wait=16.051s, combine=0.072s`.

## Next
- Periodic **Codex Astra 6.3 `xhigh` cumulative diff sweep** (`348598c280..HEAD`, W28N–28P) → **Wave-28Q** (`RaggedPrefillKernel` `H64` `0-ULP` vs `H64_D16_RC16` SLM & KV-reload slash, prompt staged at `/tmp/w28q_opus_prompt.md`).
