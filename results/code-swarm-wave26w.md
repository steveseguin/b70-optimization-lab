# Wave-26W: FP16 `gdn_qkv_gate` Output Across **BOTH `XeBit4` (`12,440 tok/s` ATH!) & `UD-Q4_K_XL` (`10,479 tok/s` ATH!)**, & Linux-CI Host Fixes (`Fixes #625`, `Fixes #626`, `Fixes #628`)

- **Base commit:** `1bfbcc0049` (Wave-26V)
- **Installed binary (`arcane/build/b70_engine` & `~/.local/bin/b70_engine`):** SHA-256 `c75043bbd00637dcee0a6f52e9a5f1e6ac06b445c86f760bcdc41327108673a2` (`217 MiB`, `978 s`, **`qwen4_tu.o` + `muse_tu.o` + `b70_engine_main.o`**, `5/8` TUs reused, `TRACKA_INCLUDE_DIFF=0`, `COLON_PATHS_COUNT=0`, `model_factories.hpp` untouched, NEO `26.44` + IGC `2.43.9`)
- **`.ze_info` audit vs Wave-26V (`c6a54b31...`):** `images=62 (+1)`, **`kernels=5158 (+9 exact)`**, **`spills=6 (+0)`**, **`private_kernels=21 (+0)`**, **`thread_buffer_kernels=33 (+0)`**, **`new_or_changed=[]`**
- **Kernel GPU faults (`journalctl -k --since "2026-12-23 11:53:52"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — FP16 `gdn_qkv_gate` Output + FP16 `conv1d`/`gdn_norm_sig` Readers (`B70_QWEN4_GDN_QKV_FP16=1`)
- **Author:** Claude Opus 5.6 `high` (**33-for-33**, Card `4` `0000:a3:00.0`)
- **Auditor:** Gemini 4 Carbon Pro (`7847ce9f`) — **`GO-WITH-FIXES`** (`0` P0, `1` P1, `3` P2): fixed the P1 divergent lexical `es::barrier()` in `qwen4_q8p::Int8Kernel` (`HALF` path) to a single uniform `es::barrier()` outside `if (live)` and applied the P2 `aligned_hc(z_f16)` guard in `qwen4_graph.hpp:8954,8966`.
- **Files:** `qwen4_graph.hpp`, `qwen4_hc_prefill_fast.hpp`, `qwen4_prefill_fusion_fast.hpp`, `qwen4_q8p_prefill_fast.hpp`, `qwen4_xb_prefill_fast.hpp` (`INCLUDE_DIFF=0`).
- **Bytes saved per GDN layer (`M=2048`):** projection write `100.7 → 50.3 MB`, `conv1d` read `92 → 46 MB`, norm gate read `33.6 → 16.8 MB` (64-byte cache-line stores, `0` extra permanent VRAM, safe `launch_widen` fallback if fused norm isn't used, strictly excluded from `Lossless` and `verify_mode_on()`).
- **Card-4 standalone cold ABBA (`M=2048`):** `conv1d` `245→172 µs` (**`1.42×`**, `1.77×` @ `M=512`), `Q4G norm` `1.19×`, `XEB norm` `1.14×`, `XEB qkv` `1.09×`, `Q4G qkv` `1.02×`; `20/20` determinism, `grf=128 spill=0 priv=0 tb=0`, `0.831% → 0.831%` normal rel-L2.

## 2. Track B — Linux-CI Host Fixes (`Fixes #625`, `Fixes #626`, `Fixes #628`)
- **Author:** Kimi K3.2 Flash `high` (`4m02s`) + Carbon Pro Auditor B (`fcc590df`, **`GO`**, `0` P0, `0` P1, `3` minor non-blocking P2 notes).
- **`#628` (`test_w17b_json_protocol.py`):** added test-local ADL `engine_kv_name(const Worker&)` overload and asserted `kv=f16` in every `@@READY` transcript (`16/16 OK`).
- **`#625` (`b70_engine.cpp`, `test_b70_engine_cli_flags.py`):** removed extra `wide_slots > 1` guard in dynamic-pack `engine_kv_name` so forced-wide 1-slot Inkling (`--wide --slots 1 --serve`, `--wide-bench 1`) reports `kv=q4` under `B70_INK_WIDE_KV_Q4=1` (`12/12 OK`).
- **`#626` (`arcane/include/runtime/muse_df2_validate.hpp`, `muse_glimmer_dflash_host.hpp`, `b70_engine.cpp`, `tools/test_analyze_arcane_tu_coupling.py`):** byte-faithful extraction of Muse DF2 constants & pure-CPU GGUF validator (`0` diff lines), zero analyzer allowlist changes, `0` boundary violations (`fanout=2` -> strictly `muse_tu.o` + `b70_engine_main.o`), `model_factories.hpp` untouched.
- **All host tests green:** analyzer `23/23` (`0` violations), W17B `16/16`, CLI `12/12`, Muse CPU draft `8/8`, Inkling serve `18/18`, TU decoupling `2/2`, `#606` guards `33/33`.

---

## 3. Card-0 (`0000:43:00.0`) Verification Suite (`B70_HOST_CACHE_MB=0`)
- **Lossless `0-ULP` Parity (`--mode lossless --kv f16`):** **`3/3 EXACT=True`** (`q4g_flat`, `xeb_flat`, `q4g_wide_s16`).
- **Paired Strict `#619` Quality Gate (`30` rows: `Q4G` & `XEB` × `18` chat-JSON + `12` code/math@384, `0` vs `1`):** `json strict 17->17/18` (`both_pass=16`, `new_only_fail=1`, `legacy_only_fail=1`, `both_fail=0`), `retrieval 18/18 -> 18/18`, `exact_hash=13/18`, `text same=0/12` (`coh_bad=0`).
  - **Case-label reconciliation for `#630` (labels below corrected against retained `results/code-swarm-wave26w.json` — `card0_verify.quality.json_summary.per_case` and `rows`, which agree — without modifying that historical JSON):**

    | Test | FP16 QKV off (`0`) | FP16 QKV on (`1`) | Exact hash | Aggregate role |
    |---|---|---|---|---|
    | `q4g_flat_spd_q8/json_4k` | pass | pass | same (`True`) | `both_pass` (**not** the legacy-only failure; this report previously mislabelled it here as a `"17"` string→integer fix) |
    | `xeb_flat_spd_q8/json_4k` | pass | fail `json_parse` | different (`False`) | `new_only_fail=1` |
    | `xeb_flat_spd_q8/json_8k` | fail `json_parse` | pass | different (`False`) | `legacy_only_fail=1` |

  - **Unverified causes:** `code-swarm-wave26w.json` did not retain raw final text for these cases, so both the previous markdown-fence cause description and the `"17"` string-to-integer fix description are **unverified against the retained 26W raw JSON**. The retained receipt establishes only the pass/fail flags, `json_parse` error classes, and hash equality shown above.
  - **Explicit metric distinction:** `18/18` retrieval gates pass in both arms; strict JSON passes `17/18` in both arms but the failing request changes (`new_only_fail=1` and `legacy_only_fail=1` are separate `xeb_flat_spd_q8` cases, not a tie on the same case); `13/18` JSON cases have exact final-content hashes (the 5 mismatches are the 2 failing rows above plus `q4g_flat_spd_q8/needle_8k_late`, `q4g_wc_bal_q8/needle_8k_late`, and `xeb_flat_spd_q8/needle_8k_late`); the `12` code/math text cases are `12/12` coherent (`coh_bad=0`) with `0/12` exact text hashes; and `3/3` separately tested Lossless controls (`card0_verify.parity`: `q4g_flat`, `xeb_flat`, `q4g_wide_s16`, `--mode lossless --kv f16`) remain `EXACT=True`.
  - **Interpretation and fallback:** this is a non-Lossless FP16 QKV quality tradeoff in the default-enabled non-Lossless path — coherent output and passing retrieval do not imply exact or strictly JSON-valid output — **not** an across-the-board regression and **not** a Lossless failure (FP16 QKV is excluded from Lossless and `verify_mode_on()`). The `B70_QWEN4_GDN_QKV_FP16=0` fallback remains preserved for strict-output users; this is not a request to change global defaults before qualification.
  - **Raw output retention going forward:** Wave-26X recorded raw failing text in `results/code-swarm-wave26x.md`, and starting with Wave-26Y full raw final outputs and token IDs are retained directly inside `results/code-swarm-wave26y.json`, so future label reconciliations do not depend on inference from error classes alone.

### 3.1 Uncached Warm-PLE `PROF=0` ABBA (`0→1→1→0` on `B70_QWEN4_GDN_QKV_FP16`, `--spec 0`, **`7/7` ATHs!**)
| Cell | `L` | `OFF` ms (`tok/s`) | **`ON` ms (`tok/s`)** | Speedup | VRAM |
|---|---:|---:|---:|---:|---:|
| **`xeb_p4k_bal_q8`** | `3,676` | `316.42` (`11,617.5`) | **`308.80` (`11,904.0` ATH!)** | **`1.0247×`** | `20.49 GiB` |
| **`xeb_p4k_spd_q8`** | `3,676` | `303.63` (`12,106.9`) | **`295.50` (`12,439.8` ATH!)** | **`1.0275×`** | `20.49 GiB` |
| **`xeb_wc8k_bal_q8`** | `7,352` | `727.08` (`10,111.7`) | **`710.86` (`10,342.4` ATH!)** | **`1.0228×`** | `21.32 GiB` |
| **`q4g_p4k_bal_q8`** | `3,676` | `383.48` (`9,585.9`) | **`377.56` (`9,736.1` ATH!)** | **`1.0157×`** | `24.43 GiB` |
| **`q4g_p4k_spd_q8`** | `3,676` | `356.69` (`10,305.9`) | **`350.81` (`10,478.7` ATH!)** | **`1.0168×`** | `24.43 GiB` |
| **`q4g_wc8k_bal_q8`** | `7,352` | `860.29` (`8,546.0`) | **`849.70` (`8,652.4` ATH!)** | **`1.0125×`** | `25.08 GiB` |
| **`q4g_wc8k_spd_q8`** | `7,352` | `803.74` (`9,147.2`) | **`791.34` (`9,290.5` ATH!)** | **`1.0157×`** | `25.08 GiB` |

### 3.2 Direct-EOF `B70_PROF=1` (`p4k_bal_q8`, `3,676` tok, `steps=2`, `33` lines each)
| Model | `wall` ms/step | `gdn_conv1d` | `gdn_norm_sig` | `gdn_qkv_gate` | `gpu_busy` |
|---|---:|---:|---:|---:|---:|
| **`Q4G` `0 → 1`** | `188.416 →` **`184.576` (`-3.840 ms`)** | `6.960 →` **`4.797` (`1.451×`)** | `4.735 →` **`3.884` (`1.219×`)** | `19.235 →` **`18.494` (`1.040×`)** | `99.3%` |
| **`XEB` `0 → 1`** | `158.636 →` **`154.647` (`-3.989 ms`)** | `7.069 →` **`4.998` (`1.414×`)** | `4.870 →` **`4.135` (`1.178×`)** | `14.317 →` **`13.590` (`1.053×`)** | **`99.8%`!** |

---

## 4. Live `8K` HTTP `6×1` Code-Swarm Showcase (`--ctx 12288 --slots 32 --mode balanced --kv q8_0 --server-env B70_HOST_CACHE_MB=256`, `err=0, faults=0`)

| Cell | Prompt (`hit %`) | Out tok/s | Prefill tok/s | TTFT p50/p95 ms | ITL p50/p95 ms |
|---|---|---:|---:|---:|---:|
| **`xeb_6x1_shared C=96`** | `7,316` (`74.3%`) | `1,932.7` | `100,899.4` | **`4,469 / 5,895` (ATH!)** | `23.4 / 91.1` |
| **`xeb_6x1_indep C=48`** | `7,541` (`0.0%`) | `787.4` | `34,584.2` | **`8,985 / 10,033` (<9s ATH!)** | **`20.8 / 23.3` (ATH!)** |
| **`q4g_6x1_shared C=96`** | `7,316` (`74.3%`) | `1,774.4` | `91,776.3` | **`4,824 / 6,363`** | `25.0 / 83.6` |
| **`q4g_6x1_indep C=48`** | `7,541` (`0.0%`) | `739.1` | `31,961.7` | **`9,835 / 11,046` (<10s ATH!)** | **`21.3 / 22.4` (ATH!)** |

---

## 5. Next Wave (Wave-26X, Strictly 1-TU `qwen4_tu.o`!)
- **Track A (`qwen4_tu.o`, `18.25–18.99 ms/step = 10–12%` of ALL prefill wall across BOTH `XeBit4` AND `UD-Q4_K_XL`!):** `hc_up` (`10.15 ms` XEB / `11.02 ms` Q4G, `292 GB/s`, `80.5` lnch) + `hc_down_inject` (`8.10 ms` XEB / `7.97 ms` Q4G, `174 GB/s`, `80.5` lnch) — both under half of B70's `565 GB/s` `hc_combine` roofline!
- **Track B (pure Python, zero C++ TUs):** **`#620`** (`prefill_quality_gate.py` exact JSON whitespace/hash) + **`#622`** (Windows archive dry-run UTF-16 & reserved device names).
