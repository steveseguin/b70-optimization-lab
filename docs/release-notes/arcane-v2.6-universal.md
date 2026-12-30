# Arcane v2.6-universal — release notes

`models: opus=W38 kimi=W38 astra=W38 carbon=W38`

Arcane is the lab's single unified inference runtime for Intel Xe2 (Arc Pro B70): one binary (`bin/arcane`) and one shared kernel layer for all supported model families. **`v2.6-universal`** ships the **DeepSeek-V4.1-Flash-1214 Waves `28A–38`** campaign (`6×` B70 `EP=6`) and the **Muse-Glimmer-1.5-30B Waves `2B–2Z`** campaign (`1×` B70, Wave-2Z `muse_tu.o` compiled into this binary) since `arcane-v2.5-universal`. Headline results include **DeepSeek `s64 → s128` wide serving** (`2M` allocated context capacity across `128×16K` slots — not `2M` populated prompt tokens, **`1,205–1,248.6 tok/s`**, lossy FP4 KV), **opt-in lossy `--kv fp4`** (`890 B/tok` compressed KV vs `3,200 B/tok` FP16 compressed KV = `3.60×` smaller compressed KV only; configured `256K`/`512K`/`1M` context probes fed `65,584`/`32,816`/`16,432` observed prompt tokens with `--spec 0`), **`#641` wide causal-cone** (`1.71×` Lossless passing W36 gate; W36 Balanced `1.27×` stage gate failed and is unqualified — superseded by passed W37 4-slot Balanced `+25.19%` and W38 ramp ABBA) + real **`WR→WC` prefix cache** (`17.41×`), **`BAL_ROW_CONE=1` default-ON** with `ramp256=0` (`P4K` `+26.1%` vs W36), `0-ULP` Lossless prefill wins, and the **Muse Lossless `0-ULP` prefill/drafter stack** (`ExactTeam` / `FA2-128 Exact` / `SimtXmx` / `SimtXmxQ80Col16`).

> **Precision labels:** Lossless mode is `0-ULP` (FP16 KV). Balanced and Speed are lossy quality modes (DeepSeek Balanced keeps FP16 KV but uses lossy TP/DPAS paths; Speed/Muse Q8-KV lanes are lossy). DeepSeek `--kv fp4` is **explicitly lossy FP4 KV**, never Lossless and never presented as `0-ULP`.

## Download

| | |
| --- | --- |
| Tag | `arcane-v2.6-universal` (packaged from commit `b9cb55b998`) |
| Asset | [`arcane-v2.6-universal-bmg_g31-ubuntu2404-x86_64.tar.gz`](https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.6-universal/arcane-v2.6-universal-bmg_g31-ubuntu2404-x86_64.tar.gz) |
| Size | `87,585,748` bytes (`84 MiB`) |
| SHA-256 | `832bcbda7534aeea77d2e48688bd3759a70ae9b2e4a0a63792da591b5a972723` |
| `manifest.json` SHA-256 | `4871515a1f89441007e1e45b18c298f352086cde461d4df2210260bf42b2adc4` (`6,934` bytes, `6.8K`) |
| `bin/arcane` SHA-256 | `08eebe1050426c7731fa83a27f4ee74d4cf859096a6067a95d1188a696f17fec` (`267,508,272` bytes, `256 MiB`) |
| `bin/arcane_tokenizer` SHA-256 | `79456a42cb6fc953844e4cf98607c79cd95488ae502216a146ef768d31541e24` (`353,376` bytes) |
| `serve/universal_server.py` SHA-256 | `44e00bfa30c3a56bfa8f2c037731c074fba52bdea8952120133aac38e8714016` (`546,204` bytes) |
| `serve/tts_helper_server.py` SHA-256 | `883cf12d02538a8355fe37cfb1cdb096458368324f8bb879aaf9c2b9ac34536e` (`95,558` bytes) |
| `serve/audio_helper_server.py` SHA-256 | `bcb0eddcf8a8c5bded2e3716036415490b6aeaa5059f5d627543e07fa0819b04` (`38,569` bytes) |
| Release page / checksums / manifest | [Tag page](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v2.6-universal) · [SHA256SUMS.txt](https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.6-universal/SHA256SUMS.txt) · [manifest.json](https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.6-universal/manifest.json) |
| Machine-readable lab receipts | [`arcane-v2.6-universal-release-receipts.json`](arcane-v2.6-universal-release-receipts.json) |

The bundle carries its own SYCL / Level Zero / UMF runtime so no Intel oneAPI install is required on Ubuntu 24.04+ (`glibc ≥ 2.39`) x86-64 hosts. It ships `bin/arcane`, `bin/arcane_tokenizer`, `serve/universal_server.py`, `server.py`, `serve/audio_helper_server.py`, `serve/tts_helper_server.py`, `serve/examples/tts_browser_demo.html`, `chat.html`, `configs/`, `scripts/on-card.sh`, `manifest.json`, and `share/dsp-vocab-freq.txt`. `bin/b70_engine`, `bin/ink_run`, `bin/ink_run_multi`, and `bin/inkling2` are compatibility symlinks to `bin/arcane`.

```bash
# Download SHA256SUMS.txt and manifest.json from the release alongside the tarball:
sha256sum -c SHA256SUMS.txt   # tarball: OK, manifest.json: OK
tar xzf arcane-v2.6-universal-bmg_g31-ubuntu2404-x86_64.tar.gz
```

Or update an existing CLI installation (`b70 pull --engine-only` installs the release pinned by the running CLI without fetching weights; the bundle CLI enforces `--kv fp4` on `balanced` or `speed` only and rejects it under `lossless`):

```bash
bash scripts/install-b70.sh
b70 pull --engine-only
# DeepSeek-V4.1 long context (lossy FP4 KV, opt-in, Balanced/Speed only; --spec 0 matches the W38 probe and disables auto-attached DSpark):
# b70 serve deepseek-v4.1-flash-1214 --cards 0,1,2,3,4,5 --quality balanced --kv fp4 --ctx 1048576 --spec 0
```

## Packaged Artifact & Zero-oneAPI Verification

Measured `.ze_info` for the shipped `bin/arcane` (`08eebe105042…`, `V26_ZEINFO`):

```text
images=64, kernels=5960, spills=6, private_kernels=21, thread_buffer_kernels=33, new_or_changed=[]
```

- **Archive checksums:** top-level `sha256sum -c SHA256SUMS.txt` → `OK` for both the tarball and `manifest.json`; inside the unpacked bundle, `sha256sum -c SHA256SUMS.txt` → **22/22 `OK`** (including `bin/arcane`, `manifest.json`, and `serve/universal_server.py`). The unpacked `bin/arcane` re-hashes to `08eebe1050426c7731fa83a27f4ee74d4cf859096a6067a95d1188a696f17fec`.
- **Zero-oneAPI CLI smoke:** `env -i PATH=/usr/bin:/bin LD_LIBRARY_PATH=<dir>/lib ./bin/arcane --help` → `OK` with no `/opt/intel/oneapi` environment.
- **Clean dynamic linkage:** `ldd bin/arcane` has `0` `/opt/intel/oneapi` dependencies (`ZERO_ONEAPI_LDD_CLEAN=1`).

## Live `v2.6` Release-Binary Verification (`bin/arcane` `08eebe105042`, `6× B70 EP=6`)

All live release-binary checks below ran the exact shipped engine hash `08eebe1050426c7731fa83a27f4ee74d4cf859096a6067a95d1188a696f17fec` with `V26_NEW_GPU_FAULTS=0` (`TOTAL_NEW_GPU_FAULTS=0`).

- **Pre-release Astra `xhigh` cumulative sweep (`W35..W38`) P1 fix (`b9cb55b998`):** previously, abandoning a non-final dirty cone slot and reusing it through a cache-missing `WR` could abort the request (or poison sibling state). The fix resets the abandoned dirty cone slot cleanly on `WR` miss without aborting sibling requests. Live repro receipt:
  - Sibling slot `1` prefilled first (`WC`), then slot `0` left dirty by a non-final 6-field `WC` (`future_tokens=2048`); slot `0` reused via unrelated `WR` (cache miss, `restored=0`) → reset completed in **`0.15 ms`** (`@@WROK 0 0 0.15`).
  - Fresh `WC(pos0=0)` on slot `0` succeeded, then wide decode `W 2` ran both slot `0` and the intact sibling slot `1` together: `@@WTOK 223 18636 95.96`.
  - Result line: `V26_P1_REPRO_PASS rc=0 stderr_issues=0` (`0` `WARN`/`ERROR`/fault/exception lines in stderr).
- **`slots1_parity` vs W37 baseline (`5103f44945d1…`, `f16` KV, `--spec 5`, `ctx=16384`, `B70_HOST_CACHE_MB=0`):**
  - `ok=True`, `bal_rb_0ulp=4/4` (Balanced rollback `B70_DSV41_BAL_ROW_CONE=0` vs W37 default-0, `4/4` `0-ULP` token match; Balanced is a lossy mode overall).
  - `bal_def_banner=1` (`bal_row_cone` default-ON banner on new binary; all 4 default-arm workloads completed and matched W37 token-for-token in this gate).
  - `lossless_0ulp=4/4` (Lossless new vs W37 `0-ULP` exact).
  - `0` `mem_tight_notes`, `elapsed_s=285.78`, `TOTAL_NEW_GPU_FAULTS=0`.

## DeepSeek-V4.1-Flash-1214 Headline Results (`6× B70 EP=6`, `UD-IQ2_XXS` + `engram-MXFP8` + `dspark-Q8_0`)

Full Wave-38 receipts and per-arm tables: [`results/deepseek41-wave38.md`](../../results/deepseek41-wave38.md) · [`results/deepseek41-wave38.json`](../../results/deepseek41-wave38.json). Prior waves: [`wave35`](../../results/deepseek41-wave35.md), [`wave36`](../../results/deepseek41-wave36.md), [`wave37`](../../results/deepseek41-wave37.md), and `results/deepseek41-wave30a.md`–`wave34.md`.

### `s64 → s128` Wide Serving and Long-Context Lossy FP4 KV

| Workload | Mode / KV precision | Result | Notes |
| --- | --- | --- | --- |
| `s128_fp4_ctx4096` (`slots=128`) | Balanced (lossy) · **lossy FP4 KV** | **`1,205.35 tok/s`** | `128/128` complete, `W128_med=106.194 ms`, `+24.15%` vs W34 `s64` (`970.87`) (W35) |
| `s128_fp4_ctx16384` (`128×16K`) | Balanced (lossy) · **lossy FP4 KV** | **`1,206.82 tok/s`** | **`2M` allocated context capacity** (`128×16K = 2,097,152` token slots allocated, not `2M` populated prompt tokens), `W128_med=106.064 ms` (W35) |
| `s128_indep_fp4` (`128` distinct prompts) | Balanced (lossy) · **lossy FP4 KV** | **`1,246.12 tok/s`** (W35) → **`1,248.56 tok/s`** (W38 control) | W38 `W128_med=102.52 ms`, `0.9998×` vs W37 reference `1,248.78 tok/s`, `EP_EARLY_SHEXP_MAX_M` default `128` |
| `slots=1` `--ctx 262144` (`256K` configured) | Balanced (lossy) · **lossy FP4 KV** (`--spec 0`) | `pf 3,030.3` / `dec 29.19 tok/s` | `4.95 GiB` min free/card (`4.954`), needle **PASS** (`65,584` observed prompt tokens fed; `8`-token/EOS decode reply, not a filled `256K` prompt) |
| `slots=1` `--ctx 524288` (`512K` configured) | Balanced (lossy) · **lossy FP4 KV** (`--spec 0`) | `pf 2,958.6` / `dec 25.98 tok/s` | `4.89 GiB` min free/card (`4.885`), needle **PASS** (`32,816` observed prompt tokens fed; `8`-token/EOS decode reply, not a filled `512K` prompt) |
| `slots=1` `--ctx 1048576` (`1M` configured) | Balanced (lossy) · **lossy FP4 KV** (`--spec 0`) | `pf 2,765.6` / `dec 30.02 tok/s` | `4.71 GiB` min free/card (`4.711`), needle **PASS** (`16,432` observed prompt tokens fed; `8`-token/EOS decode reply, not a filled `1M` prompt) |

- **Opt-in `--kv fp4` (`Wave-31`, extended through `256K–1M` configured context in `Wave-38`):** Exact-890 SoA layout at **`890 B/tok` compressed KV** vs `3,200 B/tok` FP16 compressed KV (**`3.60×` smaller compressed KV only**; weights and non-compressed/SWA buffers are unchanged; `k.quality_mode |= (1 << 24)`). FP16 KV remains default and is mandatory for Lossless; `--kv fp4` is opt-in for `balanced`/`speed` only. At `Wave-31` qualification on `64K` needles, FP4 hit `3/3` and FP16 hit `3/3` (`64/64` exact greedy match, `prefix_match_mean=1.0`), and `P16K/P32K/P64K` prefill ran at `2,779.1 / 2,972.7 / 3,043.7` vs `2,824.1 / 3,031.5 / 3,106.6 tok/s` FP16 (`0.980–0.984×`, `16/16` exact token match each).
- **Honest decode note on lossy FP4 KV:** because FP4 KV is lossy, it can lower speculative draft acceptance on math/prose (`Wave-31` `slots=1` Balanced `spec=5`: `code` `+3.69%` `99.07` vs `95.54 tok/s`, `math` `-23.61%` `107.49` vs `140.72`, `prose` `-20.15%` `69.48` vs `87.01`). Use it for long-context capacity and wide concurrency where its compressed-KV footprint (`3.60×` smaller compressed KV) pays off; the long-context probes above used `--spec 0` (`gen=16` cap, stopping at `8` tokens/EOS).

### Wide Causal-Cone, Prefix Cache, and Closeout Balanced Defaults (Waves `36–38`)

| Feature | Measured result (`6× B70 EP=6`) | Exactness / quality scope |
| --- | --- | --- |
| **`#641` wide causal-cone cold prefill** (`wide_cone=1`, `Wave-36`) | Lossless `358.69 → 210.16 s` (**`1.7067×` ≈ `1.71×`**, W36 stage gate **PASS**); Balanced `62.70 → 49.35 s` (`1.2704×` ≈ `1.27×`, **W36 stage gate `FAIL` — unqualified in W36**) | `exact_1v0=True`, `match_frac=1.0` on both Lossless and Balanced runs (Balanced mode itself remains lossy); W36 Balanced `wide_cone_cold_bal_abba` failed its stage gate and is superseded by passed W37 4-slot Balanced `WC` (`+25.19%`) and W38 `bal_ramp256_abba`; `0` new kernels, `0 B` extra VRAM |
| **`Buffers::add/check` `O(n log n)`** | `82 → 5.7 µs` at `522` spans | Host-side bookkeeping speedup |
| **Real `WR→WC` wide prefix cache** (`s64_wr_wc_cache`) | **`76.38 → 4.39 s` (`17.41×`)** | `restored_mean=2048.0`, `WR_ms_sum=84.47 ms` (`1.32 ms/slot`), `W64_med=67.651 ms` |
| **`BAL_ROW_CONE` (`Wave-37` opt-in → `Wave-38` default-ON)** | W37 4-slot wide `WC` **`+25.19%`** (`wc_speedup=1.2519×`, **PASS**); W37 `slots=1` Balanced `+14.28%` (`P4K` `2,113→2,602 tok/s`, **W37 harness stage gate `FAIL`** — `all_4_arms_ok=False` due to harness key bug `t in ab` vs `f"{t}_arm" in ab`) | Balanced/Speed (lossy modes); Lossless untouched (`banner=0`, `0-ULP` unchanged); rollback `B70_DSV41_BAL_ROW_CONE=0`; single-slot default-ON later qualified in W38 `bal_ramp256_abba` (`ok=True`) |
| **`BAL_ROW_CONE=1` default + auto `ramp256=0`** (`Wave-38`, `bal_ramp256_abba`) | `P4K` `2,592→2,666 tok/s` (`2,592.21→2,665.85`, **`+26.1%` vs W36 `2,113`**), `P8K` `2,930→2,976 tok/s` (`2,975.77`, **`+21.1%` vs W36**), `P16K` `3,120` (`3,119.73`), `P32K` `3,199` (`3,199.04`); mean speedup `1.0141×` (`+1.41%`) | Balanced (lossy) `f16` KV, `token_exact_all=True`, `match_min=1.0`, `ok=True` |
| **60K needle quality gate** (`Wave-38`, `~60K` filler) | `pf` `3,097 → 3,189 tok/s` (`off` `3,098.91 / 3,095.51 / 3,097.29` vs `default` `3,189.20 / 3,190.29 / 3,191.04`) | Needles `BLUE-COMET-7419` **`3/3` default and `3/3` off**; canonical `code/math/prose` token match fraction `1.0` |
| **`EP_EARLY_SHEXP_MAX_M=128` default** (`Wave-37` → `Wave-38`) | **`+0.70%`** `W128` (W37 A/B) | Default `128` exercised in W38 `s128_indep_fp4_control` (`ep_early_sh_max=128`, `1,248.56 tok/s`, `-0.02%` vs W37 control) |

### `0-ULP` Lossless Prefill & Speculative Decoding Wins (Waves `28A–34`)

- **Lossless register-tiled & MoE prefill (`0-ULP`):**
  - `W30A` register-tiled Lossless `Q8_0` / `Q5_K` prefill (`B70_DSV41_LL_PF_FAST=1`): `P2048` `337.65→366.00 tok/s` (`+8.39%`), `P4096` `401.89→434.20` (`+8.04%`), `P8192` `453.86→493.25` (`+8.68%`), `6/6` Lossless + `5/5` Balanced exact parity.
  - `W33` ESIMD `grf_size<128>` `NM=4` zero-barrier routed-MoE Lossless prefill: `P2048` `366.25→392.53` (`+7.18%`), `P4096` `436.07→487.53` (`+11.80%`, `ep_moe_s` `3.387→2.369 s`), `P8192` `497.46→545.82` (`+9.72%`), `P16384` `526.22→570.53` (`+8.42%`), mean `+9.28%`, all `4/4` `0-ULP` exact.
  - `W34` `IQ2_XS` Lossless `0-ULP` prefill enabled on the `6` `IQ2_XS` layers (`ep_moe_s` `-185 ms`) plus `s64` single-read `wo_a`/`wo_b` (`s64_woa_once` `911.56→974.20 tok/s`, `+6.87%`).
- **`#637` distributed source-20 indexer (`W30B`):** `0-ULP` indexer distributed across ranks `3/4/5` (`0` new kernels); Balanced (lossy) `P64K` `2,740.94→2,845.24 tok/s` (`+3.81%`, `select_topk_s` `-894.2 ms`) plus P0 GCC 13 `libstdc++` lost-wakeup workaround.
- **DSpark `TP6` vocab-row head sharding (`W30C`, `0-ULP`):** `5×21,504 + 21,760 = 129,280` vocab rows sharded across 6 ranks; Balanced (lossy) `canon_mean` `100.64→103.81 tok/s` (`+3.17%`, `draft_ms/step` `-24.34%`) with target verification unchanged.
- **`DICE` Markov-tree child expansion (`W30D`):** auto-ON in Balanced/Speed (lossy modes), auto-OFF in Lossless/offload (`B70_DSV41_DDTREE_DICE`); Balanced (lossy) `canon_mean` `103.84→105.89 tok/s` (`+2.93%` time-weighted).
- **DSpark fast MXFP4 / ring-direct (`#638`, `W30F`, `0-ULP`):** `Mxfp4RoutedHitsFastKernel` `2.00–2.49×`, `DsparkRingKeys` direct ring read `1.48–1.56×`; Lossless `slots=1` `canon_mean` `69.93→70.84 tok/s` (`+1.32%`) and Balanced (lossy) `106.80→107.84 tok/s` (`+0.88%`).
- **Wide `EP=6` prefill build-out across `Waves 28B–29M`:** stacked `0-ULP` `Q8_0_P` dense, `Q6_K`/`Q5_K` & `IQ2_S` INT8 XMX MoE, persistent-wave ragged MLA, fused `wo_a → wo_b` INT8, router/TopK fusion, owner-side INT8 pre-export, `WideTileKernel`, `commit_source` batching, and `skip_owner_wait` / parallel EP dispatch raised wide `1×6 s32` Balanced (lossy) `shared C=32` output from the `W28A` baseline `259.7 tok/s` (`indep C=32` `116.3 tok/s`) to `W29J` `447.5 tok/s` (`W29J` peak `450.9`), while single-slot `P8192` Balanced prefill rose from `1,666.2 tok/s` (`W28A`) to `2,385.24 tok/s` (`W29M`). These non-reverted waves all passed `4/4` Lossless `0-ULP` gates. (`W28O` `ffn_down_shexp` per-32-K INT8 was cleanly reverted after failing the live Balanced output gate.)

## Muse-Glimmer-1.5-30B Highlights (`1×` B70, Waves `2B–2Z`)

The Wave-2Z `muse_tu.o` kernels and headers are compiled into this `v2.6` binary (`kernels=5960`, matching the Wave-2Z `5,960`-kernel build; `bin/arcane` sha256 `08eebe105042…`). Benchmarks below used `UD-Q5_K_XL` (`muse-glimmer` 30B) + `dflash-Muse-Glimmer-1.5-30B-Q4_K_M` on `1×` Arc Pro B70 (card 0, BMG-G31); receipts are in `results/muse-glimmer-1x-wave2b.md` through [`results/muse-glimmer-1x-wave2z.md`](../../results/muse-glimmer-1x-wave2z.md).

- **Lossless `0-ULP` plain prefill & decode foundation (`Waves 2L–2M`):**
  - `Wave-2L` `ExactTeamKernel` (`NB=3` SLM BF16 VNNI teams, `ExactPTag` split reuse, `ExactPrefillKernel` `grf_size<128>`): `plain_ll` Lossless `P2048` **`444.20 → 726.42 tok/s` (`1.635×`)** and `P4096` **`439.28 → 704.46 tok/s` (`1.604×`)**, all Lossless SHAs `0-ULP` exact.
  - `Wave-2M` Tier 2B `FA2-128 Exact` + `B70_MUSE_DF2_FAST_DRAFT` (`0` added kernels): `plain_ll` Lossless `P2048` `723.7 → 792.2 tok/s` (`+9.5%`), `P4096` `700.3 → 790.9` (`+12.9%`), and `df2_ll` fast drafter `s3/s7/s15` mean D **`+6.6% / +8.8% / +10.1%`**, all emitted tokens `0-ULP` exact.
  - `Wave-2Z` `plain_ll` (`ctx=8192`, `kv=f16`, `mode=lossless`, no draft): **`5/5` golden SHAs exact** (`mean_decode_tok_s=22.4287`, `P2048_prose` prefill `797.86 tok/s`).
- **Lossless `0-ULP` DFlash-2 target/drafter GEMM acceleration (`Waves 2R–2Z`):**
  - `Wave-2R` `SimtXmxKernel` `R==1` + `ExactTeamKernel` V2 (both default ON): Lossless `s3_lin` `+4.94%`, `s7_lin` `+5.97%`, `s7_ddtree` `+6.03%`, `s15_ddtree` `+10.94%` (`32.37 → 35.91 tok/s`).
  - `Wave-2S` `SimtXmxQ80Fast` (`Q8_0_P`): Lossless `s3_lin` `+1.90%`, `s7_ddtree` `+2.71%`, `s15_ddtree` `+8.18%` (`44.68 → 48.34 tok/s`).
  - `Wave-2W` `SimtXmxAheadKernel` + fast Lossless drafter head (`B70_MUSE_DF2_HEAD_FAST_LL=1` default, target verification still `100%` `0-ULP`): in the Track-1-isolating `ll_df2_abba` benchmark (with `B70_MUSE_DF2_HEAD_FAST_LL=0` held fixed in both arms), Lossless `df2_ll_s15_ddtree` **`+12.63%`** (`48.60 → 54.74 tok/s`), `df2_ll_s7_ddtree` **`+8.79%`** (`55.22 → 60.07 tok/s`), golden SHAs exact.
  - `Wave-2Z` `SimtXmxQ80Col16` (`B70_MUSE_Q8P_SIMTXMX_AHEAD=1`, `M=9..16`, `0-ULP`): standalone **`9,811/9,811` PASS `0-ULP`**, cold-DRAM `M=9..16` `1.199–1.633×`; live `df2_ll_s15_ddtree` (`kv=f16`, Lossless) **`122.78 → 120.33 ms/step`** (`-2.44 ms`, `meanD_ratio=1.0197`, `45.27 → 46.16 tok/s`), `cross_arm_bit_identical=True`, `3/3` golden SHAs exact.
- **Speculative quality & serving throughput (lossy Balanced/Speed modes, labeled explicitly):**
  - `Wave-2B` unlocked Unsloth `dflash-Q4_K_M` constant `s/m` `VNNI=36`: non-head drafter `13.413 → 3.747 ms/step` (`3.58×`), `df2_qkv` `10.79×`, VRAM `-80 MiB` (`22.71 → 22.63 GiB`).
  - `Wave-2C` `Q5_K`/`Q6_K` in-place XMX + INT8 DPAS: `DF2 Speed` (lossy) **`23.77 → 81.81 tok/s` (`3.44×`)**, `DF2 Balanced` (lossy) **`31.45 → 76.96 tok/s` (`2.45×`)**, `P2048` `354.8 → 1,380.4` / `P4096` `355.6 → 1,348.0 tok/s`.
  - `Wave-2D`/`2E` `Q8_0_P` planar INT8 DPAS + `512`-row prefill + de-spilled split kernels: `DF2 Speed` (lossy) reached `115.11 tok/s`, `P2048` `2,086.5` / `P4096` `2,017.2 tok/s`.
  - `Wave-2I` cold-DRAM tuning + `token_embd` host placement: `DF2 Speed` (lossy) **`125.00 tok/s`** (`code 114.05 / math 195.23 / prose 65.70`, `P2048` `2,079.5`), and `B70_MUSE_HOST_EMBED=1` enabled `512K` full `f16` KV allocation in `27.70 GiB` and `1M` hybrid KV allocation in `28.11 GiB` (short `17*23=391` smoke check, not a filled-context prompt test).
  - `Wave-2Z` default Speed sanity `df2_spd_m16` (`effort=low`, `kv=f16`, lossy Speed mode): mean decode `109.73 tok/s` (`code 94.65 / math 172.71 / prose 61.82`).
- **Long-context KV & loading advances (`muse_tu.o`):**
  - `Wave-2H` opt-in `Hybrid KV` (`39× f16 SWA + 13× q8_0 global`, `B70_MUSE_HYBRID_KV=1`): allocates **`1M` (`1,048,576`) context capacity** for `UD-Q5_K_XL` + DFlash-2 in `29.44 GiB` VRAM on one B70 (verified with short `17*23=391` smoke prompt, not a filled `1M`-token evaluation; hybrid/Q8 KV is not the default `f16` Lossless path).
  - `Wave-2P` Goldilocks `Q8_0` global KV (`s8×s8` / `s8×u8` XMX DPAS, default for Balanced/Speed `--kv q8_0`, triple-locked OFF in Lossless and `--kv f16`): `hyb_64k_p16k` `P16384` prefill `1,679.4 → 1,851.3 tok/s` (`+10.24%`, lossy Q8 KV), while `plain_ll` `4/4` and `df2_ll_s3` `3/3` Lossless `0-ULP` stayed exact.
  - `Wave-2T`/`2U` `FA2-128` and `GQA16` `Q8 S8 V2` (`0-ULP` vs prior Q8-KV kernels, Speed `kv=q8_0` lane): W2T `P16384` prefill `1,878.5` vs FP16 `1,862.1 tok/s` and `P32768` `1,755.7` vs `1,741.8 tok/s` (bit-identical to prior Q8 S8 kernel).
  - `Wave-2R` `FastLoader` (`B70_MUSE_FAST_LOAD=1` default): 4-arm startup check (`pos0` pre-warmed page-cache legacy `4.61 s`, `pos1` cold NVMe FastLoader `8.138 s`, `pos2` cold NVMe FastLoader `8.199 s`, `pos3` cold NVMe legacy after `FADV_DONTNEED` `34.309 s`). Mixed warm/cold ABBA mean (`pos0+pos3` vs `pos1+pos2`) was `19.46 → 8.17 s` (`2.382×`); the `4.20×` figure compares cold FastLoader `pos1/pos2` (`8.138–8.199 s`) against the single cold legacy arm `pos3` (`34.309 s`), not a matched 4-arm cold-only ABBA.
  - `Wave-2V` 4-kernel 1-wait Split-V fused sampler (`B70_MUSE_FAST_SAMPLE=1` default): `100%` bit-identical sampled output across arms, `sample_ms` `3.8–7.1×` faster, chat decode `+1.50%` to `+1.62%` (`0 B` extra default VRAM).

## Other Included Changes (`Waves 28–38` Window)

- **Qwen4 hardening (`Wave-28D`, commit `5ed2b6f9b7`):** closed 4 real P1 bugs and 2 P2s found by a Codex Astra 6.3 catch-up audit; `qwen4_tu.o` only, `0` new spills, `XeBit4`/`UD-Q4_K_XL` Lossless `0-ULP` exact. The `Wave-27E` Qwen4 `13,103.9 tok/s` prefill and `530.4 tok/s` `1× c=8` wide DFlash-2 capabilities from `v2.5` remain present in the unified binary.
- **Unified runtime scope (`manifest.json`):** `arcane-universal` `v2.6` supports 19 architecture keys (`qwen4exp`, `inkling2`, `inkling2_loop`, `muse-glimmer`, `qwen35`, `qwen35moe`, `gemma4`, `glm4moelite`, `deepseek2`, `deepseek41`, `lfm3`, `lfm2`, `lfm2moe`, `llama`, `qwen2`, `qwen3`, `qwen3moe`, `phi3`, `minicpm5`), 7 vision architecture keys, `TP` `1/2/4/6`, `EP` `1–8`, wide batching up to `64` slots (`continuous_wide_batching`), `mtp_max_depth=7`, `dflash_max_depth=15`, native tokenizer, paged KV (`vmm_paged_kv`), and bundled SYCL/Level Zero/UMF runtime. Default quality is `lossless` (`FP16` KV); `--kv fp4` is opt-in and rejected in Lossless mode.

## Receipts and Audit Stamp

Machine-readable release and benchmark receipts: [`arcane-v2.6-universal-release-receipts.json`](arcane-v2.6-universal-release-receipts.json).

Wave-38 model stamp: `models: opus=W38 kimi=W38 astra=W38 carbon=W38`. Pre-release cumulative audits were run by Codex Astra 6.3 `xhigh` (`W35–W38` DeepSeek sweep and Muse `2U–2W` / `2X–2Z` sweeps) alongside Carbon Pro read-only audits; all P0/P1 findings folded into this release are covered by live gates above.
