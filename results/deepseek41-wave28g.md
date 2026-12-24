# Wave-28G — DeepSeek-V4.1-Flash-1214 `mla_attn_s` (FP16 Persistent-Wave Ragged Prefill + Unsliced Wide Attention)

- **Date (UTC):** 2026-12-24
- **Model:** `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ2_XXS` (`00001..00005`) + `--ple` `engram-MXFP8.gguf_file` + `dspark-Q8_0.gguf`
- **Binary:** `ee7f079881f8040a9835be6aea320ac2ee6744043e003ec380b36f834528ecbd` (baseline `4b3e6a10b55c...`, `221 MiB`, `848 s`, 1-TU `mla_moe_tu.o` only, `7/8` reused)
- **`.ze_info`:** `images=62`, `kernels=5240 (+2)`, `spills=6 (+0)`, `private_kernels=21 (+0)`, `thread_buffer_kernels=33 (+0)`, `new_or_changed=[]`
- **Flag:** `B70_DSV41_MLA_FAST=1` (stacked with `Q8P=1`, `MOE=1`, `Q6K5K=1`, `IQ2S=1`; `=0` restores exact Wave-28F behavior; `HostCacheKey` uses reserved enum code `mla_bits = 10 << 2`)
- **Files:** `arcane/src/models/deepseek41_mla_int8_fast.hpp` (new), `arcane/src/models/deepseek41_graph.hpp` (zero edits to `arcane/include/**` or `model_factories.hpp`, `0 B` extra VRAM)

## Design & Honest INT8 Decision
- **INT8 ruled out cleanly:** host FP64 sim showed INT8 keys fail `|Q|=1e3` (`cos 0.977`, worst head `0.004`), and Card-4 upper bound showed removing *all* `P*V` work from `QM8_BLOCK` yields only `1.10–1.12×` (`< 1.15×`).
- **Shipped pure FP16:**
  1. **Persistent-wave ragged prefill (`M >= 17`):** 32 blocks × up to 16 queries (`Dsv41MlaQTilePrefillKernel::run_query`), `476/476` **memcmp-equal** to `H32_SPLIT_SLM`. Card 4: `M=275` **`1.40×`** (`1,184 → 844 µs`), `M=33..400` `1.30–1.39×`, `M=512` **`1.08×`** vs `QM8_BLOCK` (`1,708 → 1,579 µs`), `M=256` `1.05×` (`834 → 795 µs`).
  2. **Unsliced wide whole-token (`M >= 13`):** Card-4 crossover proved naive `enable_splitk=false` on 16-slot slices regresses `M=17..24` (`0.72–0.86×`). Launching one unsliced kernel over all `M <= 32` slots avoids slices & Split-K partials (`96/96` **memcmp-equal** to sliced whole-token): `M=21/24` **`1.52× / 1.46×`**, `M=28/32` **`1.65× / 1.64×`**, `M=17–20` `1.31–1.35×`, `M=13–16` `1.08–1.12×`.

## Dual Audits & Pre-Build Fixes
- **Codex Astra 6.3 `high`:** initial `NO-GO` (`0 P0, 1 P1, 3 P2`) — fixed P1 cross-allocation pointer arithmetic (`uintptr_t comp_base` + explicit `nullptr` when `sel==0`), `blocks >= 1`, and `mis64` fallback (returns `false` instead of throwing); noted inherited `xe2_dsv41_mla_qtile.hpp` `uint32_t` offset at `>= 3.35M` rows (outside scope).
- **Carbon Pro `5fafffff`:** `GO` (`0 P0, 0 P1, 4 P2`) — matching fixes + `int64_t` `blocks_for` + defensive `verify_rows_ == 0 && !verify_mode_on()` on wide call site.
- Sequential `-fsyntax-only`: `BMG rc=0 (73s, 0 warnings)`, `XELPG rc=0 (56s, 0 warnings)`.

## Live `6× B70 EP=6` Verification (`TOTAL_NEW_GPU_FAULTS=0`)

### Lossless `0-ULP` Parity (`MLA_FAST=0` vs `=1`)
- `code`: **EXACT** (`63.33 / 63.22`), `math`: **EXACT** (`85.78 / 85.57`), `prose`: **EXACT** (`53.00 / 53.01`), `P2048`: **EXACT** (`330.74 / 329.82`).

### Stacked Balanced `0/1/1/0` ABBA (`slots=1`)
| Workload | `MLA_FAST=0` | `MLA_FAST=1` | Delta |
|---|---:|---:|---:|
| `canon_mean` | `89.84` | **`89.86`** | `1.0002×` (identical outputs) |
| `P2048` | `1,629.37 tok/s` (`1,256.93 ms`) | **`1,644.41 tok/s`** (`1,245.44 ms`) | **`+0.92%`** |
| `P2323` (ragged `M=275`) | `1,613.12 tok/s` (`1,440.08 ms`) | **`1,635.01 tok/s`** (`1,420.78 ms`) | **`+1.36%` (`-19.3 ms`)** |
| `P4096` | `1,750.55 tok/s` (`2,339.84 ms`) | **`1,762.61 tok/s`** (`2,323.83 ms`) | **`+0.69%` (`-16.0 ms`)** |
| `P8192` | `2,019.47 tok/s` (`4,056.52 ms`) | **`2,041.48 tok/s`** (`4,012.78 ms`) | **`+1.09%` (`-43.7 ms`)** |
| `P4096` `mla_attn_s` | `0.412148 s` | **`0.395519 s`** | **`-4.0%` (`-16.6 ms`)** |

### Wide `1×6 s32` Balanced HTTP Code-Swarm A/B (`B70_HOST_CACHE_MB=256`, `27.487 GiB`/card, `err=0`, `faults=0`)
| Workload | C | `MLA_FAST=0` Out / Steady / PF | `MLA_FAST=1` Out / Steady / PF | Out Δ / PF Δ | TTFT p50 | ITL p50/p95 |
|---|---:|---:|---:|---:|---:|---:|
| `independent` | 16 | `122.9 / 183.1 / 1,442.5` | **`124.5 / 189.7 / 1,458.8`** | **`+1.3% / +1.1%`** | `18,145 → 17,995 ms` | `54.2/55.8 → 53.3/54.8` |
| `independent` | 32 | `140.8 / 219.4 / 1,434.0` | **`143.7 / 222.8 / 1,449.9`** | **`+2.1% / +1.1%`** | `36,871 → 36,340 ms` | `72.1/238.4 → 69.0/242.3` |
| `shared_prefix` | 16 | `228.5 / 242.3 / 5,812.7` | **`233.1 / 247.3 / 5,966.8`** | **`+2.0% / +2.7%`** | `2,632 → 2,597 ms` | `54.0/55.4 → 53.0/54.4` |
| `shared_prefix` | 32 | `316.2 / 328.0 / 5,701.1` | **`331.2 / 343.8 / 5,846.8`** | **`+4.7% / +2.6%`** | `4,326 → 4,265 ms` | `71.4/223.0 → 68.3/216.2` |

### `s32` `BLOCK_PROFILE` (`MLA_FAST=1`, `independent C=32`, `463` chunks / `66,288` tok / `60.134 s` forward)
`ep_moe_s=25.045 s (41.6%)`, `mla_attn_s=8.804 s (14.6%, 19.0 ms/chunk vs 25.2 ms/chunk W28E)`, `wo_ab_s=5.258 s (8.7%)`, `hc_norm_s=4.242 s (7.1%)`, `qkv_proj_s=3.876 s (6.4%)`, `shexp_s=3.662 s (6.1%)`, `handoff_engram_s=3.504 s (5.8%)`, `router_top6_s=2.120 s (3.5%)`, `select_topk_s=1.861 s (3.1%)`, `head_s=1.159 s (1.9%)`, `commit_src_s=0.600 s (1.0%)`.

## Cumulative Gain (W28B + W28C + W28E + W28F + W28G vs Wave-28A Baseline)
- `shared_prefix C=32`: `259.7 →` **`331.2 tok/s` (`+27.5%`, `343.8` steady ATH)**, PF `4,279.4 →` **`5,846.8 tok/s` (`+36.6%`)**
- `independent C=32`: `116.3 →` **`143.7 tok/s` (`+23.6%`, `222.8` steady)**, PF `1,167.8 →` **`1,449.9 tok/s` (`+24.2%`)**
- `P8192` prefill: `1,666.2 →` **`2,041.5 tok/s` (`+22.5%`)**
