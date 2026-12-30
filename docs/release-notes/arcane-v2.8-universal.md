# Arcane v2.8-universal — release notes

`models: opus=W70 kimi=W70 astra=W70 carbon=W70`

Arcane is the lab's unified zero-oneAPI inference runtime for Intel Xe2 (Arc Pro B70). **`v2.8-universal`** packages a freshly rebuilt unified engine (`bin/arcane`), native video tools (`bin/arcane_ltx25`, `bin/arcane_minimax_h3`), and updated `b70` CLI/serving guards from annotated tag **`arcane-v2.8-universal`** (`58e767c2cc3d536b41d55f970908e6228a5b7b6b`).

## Highlights

### 1. Muse Glimmer 1.5 Multi-Wave Speedups (`Wave-2AT`, `Wave-2AU`, `Wave-2AV`)
- **`Wave-2AT`:** Hybrid per-type `1A`/`1B` `M=2..16` decode routing (`+8.29%` DF2 Balanced: `160.89 → 174.22 tok/s`) and `StripQ8pTeamKernel` GEMM v2 (`P2048` `1,988.48 → 2,019.47 tok/s`, `+1.56%`, `0-ULP` prefill parity, `0 B` extra VRAM).
- **`Wave-2AU`:** L2-resident `16K`-key slab dequantization for `FP4-G32-F16` global KV prefill (`P32K` **`+7.82%`**, `P131K` **`+22.95%`**, `P262K` **`672.87 → 909.35 tok/s` = `+35.14%`**, `0-ULP` exact parity, `0 B` extra VRAM).
- **`Wave-2AV`:** `qkv_gate` dual-arith `PackKernel<MT, both>` default-on (`-24` launches/step, `0 B` VRAM) plus opt-in multi-quant `ShadowHead` `q1` (`B70_MUSE_DF2_SHADOW_HEAD=2`, `IQ4_XS` Lossless `+5.30%` `0-ULP`, `IQ4_XS` Balanced `+2.23%` with `df2_head` `2.055×`, `UD-Q5_K_XL` Sampled `+8.32%`).

### 2. LFM2.5-24B-A2B DSpark Drafting (`#716`, `Wave-66` & `Wave-67`)
- Integrated and vectorized/tiled LiquidAI's official 328M DSpark drafter (`--draft <DSpark-F16.gguf>`): `dspark_draft` dropped `8.547 → 4.540 ms/step` (`1.88×`).
- **`P2048` Lossless (`1×` B70, `s7 pmin=0.35`):** **`165.51 tok/s` decode-only** (`+14.99%` / `1.150×` decode-only vs target-only `143.93`, `+25.2%` vs W66 `132.24`, `AL=4.410`, `100%` exact parity; short-gen completed-token wall rate `-0.98%`, `41.44 → 41.04 tok/s`, TTFT `2,794.9 → 2,899.1 ms`). **`P16K` `code`:** `59.39 tok/s` (`+23.0%` vs Wave-66 DSpark `48.30`; `-33.1%` vs matched Wave-67 target-only `88.74 tok/s`).
- **License caveat:** `LFM2.5-24B-A2B` and its DSpark drafter are released under **`lfm1.0`** (personal research/evaluation — **NOT unrestricted open source**).

### 3. IKC Phase 0a/0b Reliability & Live Bug Fixes (`#737`, `#735`, `#732`, `#717`, `#712`, `#713`)
- **IKC Phase 0a (`Wave-68`) & Phase 0b (`Wave-69`):** Removed the process-wide mutable `xe2_gqa_splitk.hpp:362` global scratch pool across all 13 direct acquisitions in 5 headers (caller-owned per-queue RAII `b70::GqaSplitKWorkspace`, `5,174/0` 0-ULP 2-queue async overlap GPU, `105/105` M-invariance, mutable-state allowlist `13 → 12`). Hardened internal registries, scanners, `xetile16_v0.hpp`, `arcane_tier_b_v0.cpp`, and `tools/xe_calib/`. *(Note: IKC remains internal/pre-publication; no external `neural.download/ikc` or public `ikc.pyz` is published in this release.)*
- **`#737`:** IKC G0 validator now requires explicit nonempty `task_gate_id` on `stable` `LOSSY` contracts and rejects waived/non-stable/ungated oracles.
- **`#732`:** `DBlaze-V4` stays strictly opt-in (excluded from all automatic discovery paths) with independent explicit `dblaze-v4` / `dblaze` / `radixark` resolution.
- **`#712` & `#713`:** Muse Phase A `--slots 2..8` rejects non-greedy sampling before `--print-dispatch` returns `0` and before weight load; managed `b70` exposes Muse `--slots 2..8` only on capable Xe2 1-card-per-replica workers (leaving legacy/Xe-LPG workers and `profile=concurrent` defaults unchanged).
- **`#735` & `#717`:** Restored the DeepSeek streamed-expert qualification hold caveat across README/site surfaces (incl. `6× UD-Q3_K_XL` and `< 6` cards), fixed the PR `#736` DeepSeek 12-task metric pairing (`48.55 / 32.26` first-100 tokens), and registered Muse CPU benchmark regressions in CI.

## Download

| | |
| --- | --- |
| Tag | `arcane-v2.8-universal` (annotated tag -> exact commit `58e767c2cc3d536b41d55f970908e6228a5b7b6b`) |
| Asset | [`arcane-v2.8-universal-bmg_g31-ubuntu2404-x86_64.tar.gz`](https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.8-universal/arcane-v2.8-universal-bmg_g31-ubuntu2404-x86_64.tar.gz) |
| Size | `95,886,755` bytes (`92 MiB`) |
| SHA-256 | `fd3a4b03725afc93faa82e54b19001721b07e77a2837d71ac174d6601c01b244` |
| `manifest.json` SHA-256 | `a73517ef0c1766717f364bd0b8cb5f61e4ddc910318d275d3c52165673b91ac5` (`4,241` bytes) |
| `SHA256SUMS.txt` SHA-256 | `bff78c6c5d722f16c27ac8e57311d53c70b3d917f4e39e88f02a167cf520d961` (`201` bytes) |
| `bin/arcane` SHA-256 | `ccea4674c4e8e3b3ed05aec0b21891987b44e7a6e4a64e9f401e9944e320bfee` (`293,355,536` bytes, `71` images, `6,421` kernels, `6/19/31`, `new_or_changed=[]`) |
| `bin/arcane_ltx25` SHA-256 | `b5f584fbcaa7dfc58d1f355d5853ad85833af7751c60ee38e50b4a79ca38112b` (`2,801,864` bytes, `59/59` `0/0/0`) |
| `bin/arcane_minimax_h3` SHA-256 | `cdc3ee895e7e530c0172de5c5f0b4801e8d49c63ff335dce2ae97a956b1635ef` (`2,919,232` bytes, `56/56` `0/0/0`) |
| `bin/arcane_tokenizer` SHA-256 | `e3fac7e64aa716104879c24123fc1a67f76cfcfdbd95ee268163d0fffec3d99d` (`375,440` bytes) |
| `serve/universal_server.py` SHA-256 | `9fbff64048534f65ad35fbad9f24c5236bc1119a9ef28fe9056cb1dc6e3fd212` (`577,246` bytes) |
| Release page / checksums / manifest | [Tag page](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v2.8-universal) · [SHA256SUMS.txt](https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.8-universal/SHA256SUMS.txt) · [manifest.json](https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.8-universal/manifest.json) |
| Machine-readable receipts | [`arcane-v2.8-universal-release-receipts.json`](arcane-v2.8-universal-release-receipts.json) |

## Verification

- `ARCANE_CHECK_TAG=arcane-v2.8-universal` — `refs/tags/arcane-v2.8-universal^{commit} == 58e767c2cc3d536b41d55f970908e6228a5b7b6b` (verified locally + GitHub API; video sources present on tag).
- `sha256sum -c SHA256SUMS.txt` — OK (outer dist and unpacked inner tree).
- Clean `env -i` zero-oneAPI `bash scripts/smoke-test.sh` — `Arcane smoke-test PASSED cleanly! Zero-oneAPI Arcane verification PASSED cleanly!`
- Clean `env -i` zero-oneAPI `bin/arcane` real generation smoke on Card 4 (`LFM2.5-24B-A2B-Q8_0.gguf`, Lossless, `kv=f16`, `temp=0`, `gen=16`) — `156.73 tok/s`, `VRAM=23.80 GiB`, `PRE_FAULTS=229 POST_FAULTS=229 DIFF=0`.
- `arcane_zeinfo.py --baseline` on `bin/arcane` — `images=71 (+0), kernels=6421 (+8), spills=6 (+0), priv=19 (+0), tb=31 (+0), new_or_changed=[]`.
- `arcane_zeinfo.py` on `bin/arcane_ltx25` (`59/59 0/0/0`) and `bin/arcane_minimax_h3` (`56/56 0/0/0`).
- Live `#712` guard check: `--slots 2 --temp 0.7 --print-dispatch` → exit `2`; `--slots 2 --temp 0 --print-dispatch` → exit `0`.
- Card-4 solo Muse smoke (`Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf`, Lossless, `kv=f16`, `gen=16`): `36.92 tok/s`, `VRAM=14.32 GiB`, `PRE_FAULTS=229 POST_FAULTS=229 DIFF=0`.
- `cli/test_b70.py` (`168` OK), `test_muse_glimmer_stage1_cpu.py` (`7/7`), `test_b70_engine_cli_flags.py` (`14/14`), `test_ikc_phase0a_negatives.py` + `test_ikc_lints.py` + `test_arcane_kernel_gate.py` (`142/142`), `g0-validate --all` (`4/4`), `env-check --strict-allowlist` (`89/65/12/0/0`).
