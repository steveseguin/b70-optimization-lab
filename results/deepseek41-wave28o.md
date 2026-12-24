# Wave-28O — DeepSeek-V4.1-Flash-1214 `ffn_down_shexp` Per-32-K INT8 — **NO-GO (Reverted)**

- **Date (UTC):** 2026-12-24
- **Model:** `unsloth/DeepSeek-V4.1-Flash-1214-GGUF` `UD-IQ2_XXS` (`00001..00005`) + `--ple` `engram-MXFP8.gguf_file` + `dspark-Q8_0.gguf`
- **Status:** **NO-GO — reverted cleanly back to Wave-28N (`ad57ebdc6b`).** All 3 model headers (`deepseek41_{graph,q8p_int8_fast,q6k5k_int8_fast}.hpp`) restored; kept only the 1-line pre-existing Wave-28N stub fix in `arcane/tests/test_dsv41_w21x_prompt_lookup_cpu.cpp`.
- **Test binary (NOT kept):** `d4b5595628ff3f8a0981dc17746aa7dcefa1752d88f1af3c1c8bef515d223410` (`225 MiB`, `images=62`, `kernels=5298 (+12)`, `spills=6 (+0)`, `priv=21 (+0)`, `tb=33 (+0)`, `new_or_changed=[]`, `TOTAL_NEW_GPU_FAULTS=0`).

## Why It Passed Microbench & Audits
- **Card-4 cold-DRAM ABBA (quant included):** `Q5_K` `M >= 17`: **`1.30–4.36×`** (`124.9→30.1 µs` at `M=32`); `Q8_0_P` `M=33..128, 144+`: **`1.05–1.84×`**; prefill tail `M=17..32`: **`1.27–1.53×`** (`M=17..32` wide decode & `129..143` honestly gated off).
- **Synthetic heavy-tail accuracy vs FP64:** `0.28–0.32%` (`Q8_0_P`), `0.47–0.50%` (`Q5_K`) vs `1.37–1.52%` per-row. All edge/refusal checks passed (`20/20`), `241/241` AOT kernels `grf=128 / spill=0 / priv=0 / tb=0`.
- **Dual audits:** **Codex Astra 6.3 `high`** (`GO`, `0/0/1 P2`) and **Carbon Pro `3cb0d2ba`** (`GO`, `0/0/3 P2`); bit-13 fix folded; `BMG rc=0 76s / XELPG rc=0 56s, 0 warnings`.
- **Lossless `0-ULP` parity:** `code`, `math`, `prose`, `P2048` all **`True`** (`0` WARN, `0` faults).

## Why It Failed Live `6× B70 EP=6` (Clean NO-GO)
1. **Cumulative INT8 coherence collapse (`B70_DSV41_SHEXP_DOWN_INT8=1`):**
   - `off_a` / `off_a2` (`=0`): `[code]` clean C++20 LRU cache (`103.03 / 103.26 tok/s`), `[math]` clean parse (`111.64 / 111.09`), `[prose]` `162` tok (`70.01 / 70.08`).
   - `on_b1` / `on_b2` (`=1`): **`[code]` degenerated to `' | 1 | 0 | 0 | 0 | 0 | ...'` for all 192 tokens** (inflating `gen` to a fake `148.27 / 148.01`!), `[math]` degraded into a confused loop (`"typo ... x^2 - 2y^2 = 1 ... should be x^2 - 2y^2 = 1"`, `96.29`), `[prose]` stopped early at `83` tok (`68.42`).
2. **3-arm isolation probe (`/tmp/w28o_iso.py`, `TOTAL_NEW_GPU_FAULTS=0`):**
   - `q5k_only` (`Q8P=0, Q6K5K=1, SHEXP_DOWN=1`): `code`, `math`, `prose` **all COHERENT**.
   - `q8p_only` (`Q8P=1, Q6K5K=0, SHEXP_DOWN=1`): `code`, `math`, `prose` **all COHERENT**.
   - `no_warmup_both` (`Q8P=1, Q6K5K=1, SHEXP_DOWN=1`, empty cache): **`[code]` immediately collapsed to `' | 1 | 0 | 0 | 0 | ...'`** and `[math]` hit the same typo loop — ruling out `HostCache` warmup and single-kernel bugs. Stacking 40-layer `ffn_down_shexp` INT8 **on top of** `Q8P+Q6K5K` INT8 exceeds real DeepSeek-V4.1 stability tolerance.
3. **~96% overlap-hidden in real unprofiled `6× EP=6`:**
   - Although `P4096 BLOCK_PROFILE` showed `shexp_s 0.252310→0.105274 s (-147.0 ms, 2.40×)`, real non-prof wall time moved only: **`P2048` `1,686.22→1,691.99` (`+0.34%`, `-4.15 ms`)**, **`P4096` `1,821.24→1,825.95` (`+0.26%`, `-5.79 ms`)**, **`P8192` `2,103.93→2,110.92` (`+0.33%`, `-12.89 ms`)**.

## Side Fix Kept
- **`arcane/tests/test_dsv41_w21x_prompt_lookup_cpu.cpp:108`:** Added missing `bool f32_shadows_valid_ = true;` stub field (pre-existing from Wave-28N). Verified: `DSV41_PROMPT_LOOKUP_CPU_OK steps=1299 (4.418s)`.

## Next
- Pivot immediately to **Wave-28P**: strictly **`0-ULP` bit-exact** `mla_attn_s` optimization (eliminate `8.1 MiB/layer` `StageWindowWideEsimdKernel` + 5→2 launches/layer, split L1/L2 cache hints + `lsc_prefetch<uint32_t, 64>`, scalarize `SLM_MASK_OFF`, drop redundant barrier). No rebuild spent on Wave-28N; Wave-28P will build directly on clean Wave-28N source.
