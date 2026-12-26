# Muse Glimmer 1.5 (`UD-Q5_K_XL`, 1× Arc Pro B70) — Wave-2K Receipt

`models: opus=kernels+graph+t2k kimi=k3.2-flash(receipts+CURRENT) astra=high-audit carbon=scout+audit`

- **Date:** 2026-12-26 (UTC), host `steve-b70s`, `1× Arc Pro B70` card 0
- **Title:** Tier 3 `Q8_0` Global-Layer `FA2-128` Prompt Attention + `GQA16 XMX Split-K` Decode Attention (`0 B` Extra VRAM, `grf_size<128>`, `0` Spills)
- **Binary:** `42fcc16c94ba4ba8ccead64a26e072f947c33dbd04efe1891c4d56e064040be6` (`241M`, rebased on `9021fdc662` / Wave-29L `915052923a`, dual-installed to `arcane/build/b70_engine` and `~/.local/bin/b70_engine`; baseline Wave-2J `545f2d0ea4ee7c4e70e2e4d44b5cd1da4118997a55401d041cb1f6c106fc0253`)
- **Scope:** `muse_tu.o` ONLY (`arcane/src/models/muse_glimmer_{fa2_128,gqa16_decode,tree,graph}.hpp`, `arcane/tests/test_muse_2k_q8_kv_xmx_gpu.cpp`); zero `arcane/include/**`, `deepseek41_*.hpp`, `mla_moe_tu.o`, `arcane_zeinfo.py`, or `MuseLayerKvDesc` edits.
- **Build & Spill Audits:** `build.sh` `rc=0` in `766s` (`6/8` TUs reused: `mla_moe_tu.o` + `muse_tu.o`); `arcane_zeinfo.py --baseline`: `images=63`, `kernels=5726 (+6)`, `spills=19 (+0)`, `private_kernels=19 (+0)`, `thread_buffer_kernels=44 (+0)`, `new_or_changed=[]`; raw `audit.py` on `b70_engine`: `{'kernels': 615, 'bad': 0}`; `syn.sh bmg` `rc=0, 0e/0w`, `lpg` `rc=0, 0e` (4 pre-existing `xe2_ops.hpp:2682` warnings).

## Env Rollback Switches
- `B70_MUSE_FA2_128_Q8` (auto/`1`; `=0` falls back to `launch_gqa_attn_impl<true>`; cascades off if `B70_MUSE_FA2_128=0` or `lossless`).
- `B70_MUSE_GQA16_XMX_Q8` (auto/`1`; `=0` falls back to `try_launch_muse_gqa16<true>`; cascades off if `B70_MUSE_GQA16_XMX=0`, `B70_MUSE_GQA16_DECODE=0`, or `lossless`).

## Toolchain Ceiling & 0-Spill Fix
`icpx 2026.3 / ocloc 26.44` caps ESIMD `grf_size<256>` at `grf_count: 128` across `b70_engine` (`total muse grf>128: 0`). Fixed spills (`11,456 B` at `BQ=16` / `576–1,920 B` at `BQ=8`) by dropping `BQ=16`/`GRF=256`, removing `part` (`+16 GRFs`), fusing K/V scaling inside `k_tile`/`v_tile`, hoisting `bad_k`/`bad_v` once per `k0` tile outside `sb`/`dt` loops, splitting int8 loads, and skipping scale prefetch under `AHEAD=1`.

## Dual Read-Only Audits & Folded Fixes (0 P0s)
- **Carbon Pro (`5f65cd5d`):** `SHIP` (`0 P0 / 0 P1 / 1 P2 / 5 P3`) — P2: `M=1` Q8 XMX decode regression (`0.86x` at `pos=2048`); P3: `tp_ == 2` startup log mismatch.
- **Codex Astra 6.3 `high` (`task-4719`):** `FIX-FIRST` (`0 P0 / 1 P1 / 2 P2 / 2 P3`) — P1: causal invariance bug in `k_cold`/`v_cold` (masked future key with `scale >= 512` switched visible safe keys from FP16 rounding to FP32).
- **Fixes folded:**
  1. `k_cold`/`v_cold` preserve FP16-rounded dequant for safe visible keys (`(sbits & 0x7fffu) < 0x6000u`), **0-ULP causal invariance** verified (`Q`/`p` remain FP16 in cold paths under `grf_size<128>` for 0 spills).
  2. Q8 XMX decode gated on `tp_ == 1 && (M >= 2 || kv_pos >= 4096)` (eliminates `M=1, pos=2048` regression and aligns startup log).
  3. Added Codex P1 causal-invariance regression test (`0-ULP` row 1 on FA2 & GQA16) + `0xff` `out`-untouched sentinel check on merged `GqaGateQuant` launches.

## Standalone Card-0 Verification (`test_muse_2k_q8_kv_xmx_gpu.cpp`, `t2k_fix`, `audit {'kernels': 450, 'bad': 0}`, `NEW_GPU_FAULTS=0`)
- `host`: **`640/640 PASS`**; `tile` (incl. causal invariance): **`165/165 PASS`**
- `fa2`: **`1,906/1,906 PASS`** (`326` cases; `normal relL2 2.30e-4 max 2.80e-3`, `huge-K relL2 3.42e-4 max 3.01e-3`, `poison relL2 2.38e-4`).
- `gqa16` (from `t2k_fix` run): `1,872` cases (`9,244` launches) + `114` merged `GqaGateQuant` `rec==ref` PASS (`normal relL2 2.39e-4 max 2.95e-3`, `huge-K relL2 3.33e-4 max 3.56e-3`, `poison relL2 2.30e-4`); sentinel in test corrected from `0x5a` to `0xff` afterward because `r.run()` pre-fills `out` with `0xff` before launch.

### Cold-DRAM ABBA (`t2k`, `rounds=3`, `>=96 MiB` L2 flush, `us/L`)
- `FA2 M=512` (pos `0` / `4096` / `8192` / `16384`): `333.4 → 243.7` (`1.37×`, `f16 85.6`), `4980.0 → 2248.7` (`2.21×`, `f16 842.8`), `9646.5 → 4270.5` (`2.26×`, `f16 1608.6`), `19084.9 → 8358.7` (`2.28×`, `f16 3167.3`).
- `GQA16 M=1` (pos `2048` / `8192` / `16384` / `32768`): `57.4 → 66.3` (`0.86×`, **gated off <4096!**) | `168.8 → 129.7` (`1.30×`) | `317.0 → 232.3` (`1.36×`) | `612.6 → 421.7` (`1.45×`).
- `GQA16 M=8`: `227.7 → 67.3` (`3.38×`) | `914.9 → 133.8` (`6.84×`) | `1871.4 → 246.9` (`7.58×`) | `3779.5 → 457.7` (`8.26×`).
- `GQA16 M=16`: `475.0 → 73.8` (`6.44×`) | `1907.2 → 151.5` (`12.59×`) | `3827.4 → 279.5` (`13.69×`, `f16 90.4`) | `7662.8 → 558.9` (`13.71×`, `f16 165.3`).

## Live Card-0 Verification & ABBA (`TOTAL_NEW_GPU_FAULTS=0`)
| Arm | Config | P (`ms` / `tok/s`) | Decode (`tok/s`, `tok/step`, `wall ms/step`) | Attention (`ms/step` [%]) | Notes |
|---|---|---|---|---|---|
| `hyb_64k_p16k_on` | `ctx=65536 kv=q8_0 speed HYBRID_KV=1 HOST_EMBED=1` | **P16384: `9,763.7 ms`, `1,678.1 tok/s`** (`wall 300.45 ms/step`) | **`93.559` (`5.25`, `53.11`)** | P: `78.843 [26.2%]`, Dec: `5.547 [10.4%]` | `code 125.791 (P=1575.9)`, `math 205.148 (P=1692.5)`, `prose 124.376 (P=1516.3)`, P sha `614a4dd350db` |
| `hyb_64k_p16k_off` | `B70_MUSE_FA2_128_Q8=0 B70_MUSE_GQA16_XMX_Q8=0` | `P16384: 11,773.6 ms, 1,391.6 tok/s` (`wall 363.31 ms/step`) | `36.347` (`3.50`, `93.93`) | P: `148.168 [40.8%]`, Dec: `46.992 [50.0%]` | **ON vs OFF:** decode **`2.57×` E2E** (`attention 8.47×` across all 52 layers), `P16384` **`1.21×` E2E** (`-2.01 s`, 52-layer `attention 1.88×`, 13 Q8_0 layers `~2.28×`), P sha `15a3c5c7c0eb` |
| `f16_64k_p16k` | `ctx=65536 kv=f16 speed HOST_EMBED=1` | `P16384: 8,704.9 ms, 1,882.2 tok/s` | `85.771` (`4.50`, `49.54`) | P: `40.150 [15.0%]`, Dec: `3.149 [6.4%]` | **Hybrid decode `93.56` beats FP16 `85.77`!** |
| `all_q8_8k` | `ctx=8192 kv=q8_0 speed HYBRID_KV=0` | `P2048: 1,089.1 ms, 1,880.5 tok/s` | — | P: `37.176 ms/step` | `code 112.918 tok/s (P=1526.1)` |
| `plain_ll` | `8K f16 lossless` | `P2048 463.2` (`72bbf20b2ce6`) | `code 25.219 (dfddca5525e4)`, `math 25.249 (6b8fa94bc693)`, `prose 25.242 (2876ef1b54c0)` | — | **3/3 + P2048 exact 0-ULP!** |
| `df2_ll_s3` | `8K f16 lossless spec=3` | — | `code 49.670 (dfddca5525e4)`, `math 59.729 (6b8fa94bc693)`, `prose 39.456 (2876ef1b54c0)` | — | **3/3 exact 0-ULP!** |
| `df2_spd` | `8K f16 speed` | `P2048 2,089.1` | `code 103.882`, `math 189.496 (6b8fa94bc693)`, `prose 67.917` | — | Zero regression vs Wave-2J (`103.864/189.529/67.870/2,092.6`) |

- **SAFETY:** `O mode 1→0→2→0` ×5 all `14e42e803951`, `code64=874876ba89b7`, CLI `17*23=391` PASS on both `8K f16 lossless` (`25.36 tok/s`) and `64K hybrid speed` (`75.70 tok/s`).
- **Wave-2K baseline note (`df2_ll` spec sweep, `math`, `gen=128`, SHA `41873888adcf`):** `spec=3 54.432`, `spec=7 57.637`, `spec=15 54.904` tok/s.
- **Next (Wave-2L — Scout `ef2819c3` Ready!):** Tier 2A Lossless `0-ULP` Prefill (`P2048 444 → ~926–1,089 tok/s`, `2.1–2.5×`): `(P, sx)` reuse (`B70_MUSE_EXACT_REUSE_P=1/0`, `-128` `split_x`/step) + `grf_size<128>` `NB=3` `TeamExactPrefillKernel` (`Q5_K`/`Q6_K`/`Q8_0_P`, `SLM 25.5–27 KiB`, `esx::fma` order) with 4-model split (`Kimi K3.1 Pro` kernels, `Opus 5.6` graph/reuse wiring, `Kimi K3.2 Flash` decoupled `<60s` harness + receipts, `Carbon Pro + Astra 6.3` audits). Future follow-up: closing the `2.6–3.1×` `q8` vs `f16` ALU/load gap so `Q8_0` KV beats `FP16` in prefill too.
