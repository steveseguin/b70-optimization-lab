# Wave-26Y: `XeBit4` `KqPlan` Reuse (**100% Bit-Identical**, **`XEB 12,178 / 12,749 / 10,571 tok/s` ATHs!**, **`828.0` out / `37,418` PF `6×1` indep!**), & `#627`/`#630` Full Live Qualifications

- **Base commit:** `96773964d8` (Wave-26X)
- **Installed binary (`arcane/build/b70_engine` & `~/.local/bin/b70_engine`):** SHA-256 `d3d43a8fffd40eb8ba7ada0bc7a430b7b09415bd0393a10322b14c6ecf03661a` (`218 MiB`, `828 s`, **strictly 1-TU rebuild: `qwen4_tu.o` only**, `7/8` TUs reused, `INCLUDE_DIFF=0`, `COLON_PATHS_COUNT=0`, `model_factories.hpp` untouched, `results/code-swarm-wave26w.json` untouched, NEO `26.44` + IGC `2.43.9`)
- **`.ze_info` audit vs Wave-26X (`660a903c...`):** `images=62 (+0)`, **`kernels=5162 (+0)`**, **`spills=6 (+0)`**, **`private_kernels=21 (+0)`**, **`thread_buffer_kernels=33 (+0)`**, **`new_or_changed=[]`**
- **Kernel GPU faults (`journalctl -k --since "2026-12-23 14:54:00"`):** **`TOTAL_NEW_GPU_FAULTS=0`**

---

## 1. Track A — `XeBit4` `moe_gate_up` `KqPlan` Reuse (`B70_QWEN4_XB_PLAN_V2=1`)
- **Author:** Claude Opus 5.6 `high` (**35-for-35**, `21m22s`, Card `4` `0000:a3:00.0`)
- **Auditor:** Gemini 4 Carbon Pro (`8f6d1fb3`) — **`GO`** (`0` P0, `0` P1, `2` minor non-blocking P2 notes).
- **Files:** `arcane/src/models/qwen4_xebit4_prefill_fast.hpp`, `arcane/src/models/qwen4_graph.hpp` (`+11/-6` combined, zero new headers, zero new kernels, `B70_QWEN4_XB_PLAN_V2=0` fallback, excluded from `Lossless` and `verify_mode_on()`, `0` extra VRAM).
- **Card-4 `moe_down` diagnosis (`DO-NOT-REPEAT` evidence):** `moe_down`'s weight-only `288.6 GB/s` profiler rate actually moves `64 MB` FP16 slots written + read back + `16 MB` output (**`~470 GB/s` real memory bandwidth**). All 6 bit-identical `down` variants tested on Card 4 were flat or slower:
  1. `256/512/1024`-col blocks to keep slots in L2 (`0.86–1.00×`; weights evict slots)
  2. Same blocks with weights bypassing L2 (`~0.5×` at `1,839+` rows)
  3. Weight lookahead / prefetch / upfront small loads (`0.84–1.00×`)
  4. Batched loads in reduce (`1.00–1.03×`)
  5. Two tiles sharing half an expert (`0.82–0.97×`, `1.00×` via SLM merge)
  6. Cheaper nibble decode timing probe (`1.00×`, invalid output)
- **Card-4 `moe_gate_up` win (Zipf 0.8 cold ABBA):** whole MoE layer **`1.043–1.046×`** (`M=512`: `925→884 µs`; `1024`: `1074→1026 µs`; `1839`: `1303→1249 µs`; `2048`: `1382→1323 µs`), `84/84` bit-identical, `24/24` determinism, `grf=128/spill=0/priv=0/tb=0`, `33/33` `#606` guards OK.

## 2. Track B — Protocol Assembly Helper & Wave-26W Reconciliation (`Fixes #627`, `Fixes #630`)
- **Author:** Kimi K3.2 Flash `high` (`3m13s`) + Carbon Pro Auditor B (`a13020ee`, **`GO-WITH-FIXES`**, `0` P0, `1` P1, `5` P2 — all fixed and verified!).
- **`#627` (`arcane/benchmarks/prefill_quality_gate.py`, `test_prefill_quality_gate.py`):** Added `assemble_generated_tokens` and `parse_g_transcript` pinning exact `F`/`WC`/`G` `pending_tok` single-emission semantics (incl. strict ASCII ints, finite non-negative `elapsed_ms`, immediate `@@EOS` vs `first_tok` check, zero silent repair). **`34/34 OK`**.
- **`#630` (`results/code-swarm-wave26w.md`):** Reconciled §3 labels directly against immutable `results/code-swarm-wave26w.json` (untouched).

---

## 3. Card-0 (`0000:43:00.0`) Verification Suite (`B70_HOST_CACHE_MB=0`, full raw outputs retained in `results/code-swarm-wave26y.json`)
- **Lossless `0-ULP` Parity (`--mode lossless --kv f16`):** **`3/3 EXACT=True`** (`q4g_flat`, `xeb_flat`, `q4g_wide_s16`).
- **Wave-26Y Track A (`XB_PLAN_V2 0 vs 1`, `30` rows via `parse_g_transcript`):**
  - `json strict 17->17/18`, `new_only_fail=0`, `legacy_only_fail=0`, `ret=18->18`, **`exact_hash=18/18`**, **`text same=12/12`**, `coh_bad=0`, **`all_same=True`**.

### 3.1 Live `#627` Qualification (`UD-Q4_K_XL`, `6` flat + `6` WC chat-JSON via `parse_g_transcript`)
| Pair | Strict JSON | Retrieval | Exact Hash | `new_only_fail` | `all_same` |
|---|---|---:|---:|---:|---|
| **`KQ_FAST_V2 0 → 1`** (default) | **`12→12/12`** | `12→12` | **`12/12`** | `0` | **`True`** |
| **`KQ_FAST_V2 0 → 2`** (opt-in byte slots) | **`12→12/12`** | `12→12` | `10/12` | `0` | `False` |

### 3.2 Live `#630` Qualification (`GDN_QKV_FP16 0 vs 1`, verbatim raw outputs retained in `code-swarm-wave26y.json`)
- Aggregate: `json 2→2/3` (`new_only_fail=1`, `legacy_only_fail=1`), `text same=0/12`, `coh_bad=0`.

| Case | `OFF` | `ON` | Exact Hash | Retained Verbatim Raw Text |
|---|---|---|---|---|
| `q4g_flat_spd_q8/json_4k` | `True` (`None`) | `True` (`None`) | `True` | off='{"service":"arc-router","ticket":"INC-4821","checksum":"A7F3C9","count":17,"status":"degraded"}' / on='{"service":"arc-router","ticket":"INC-4821","checksum":"A7F3C9","count":17,"status":"degraded"}' |
| `xeb_flat_spd_q8/json_4k` | `True` (`None`) | `False` (`json_parse`) | `False` | off='{"service": "arc-router", "ticket": "INC-4821", "checksum": "A7F3C9", "count": 17, "status": "degraded"}' / on='```json\n{"service":"arc-router","ticket":"INC-4821","checksum":"A7F3C9","count":17,"status":"degraded"}\n```' |
| `xeb_flat_spd_q8/json_8k` | `False` (`json_parse`) | `True` (`None`) | `False` | off='Reformulate the request:\n\n{"service":"ple-cache","ticket":"INC-9054","checksum":"D4E1B8","count":42,"status":"retrying"}' / on='{"service": "ple-cache", "ticket": "INC-9054", "checksum": "D4E1B8", "count": 42, "status": "retrying"}' |

### 3.3 Uncached Warm-PLE `PROF=0` ABBA (`0→1→1→0` on `B70_QWEN4_XB_PLAN_V2`, `--spec 0`)
| Cell | `L` | `OFF` ms (`tok/s`) | **`ON` ms (`tok/s`)** | Speedup | VRAM |
|---|---:|---:|---:|---:|---:|
| **`xeb_p4k_bal_q8`** | `3,676` | `305.45` (`12,034.7`) | **`301.85` (`12,178.3` ATH!)** | **`1.0119×`** | `20.49 GiB` |
| **`xeb_p4k_spd_q8`** | `3,676` | `291.93` (`12,592.0`) | **`288.33` (`12,749.3` ATH!)** | **`1.0125×`** | `20.49 GiB` |
| **`xeb_wc8k_bal_q8`** | `7,352` | `704.13` (`10,441.3`) | **`695.49` (`10,571.0` ATH!)** | **`1.0124×`** | `21.32 GiB` |
| **`q4g_p4k_bal_q8`** | `3,676` | `373.51` (`9,841.6`) | **`373.64` (`9,838.3` (ctrl))** | **`0.9997×`** | `24.43 GiB` |

### 3.4 Direct-EOF `XEB` `B70_PROF=1` (`p4k_bal_q8`, `3,676` tok, `steps=2`, `33` lines each)
- **`wall`:** `156.012 →` **`153.598 ms/step` (`-2.414 ms/step`)**
- **`moe_gate_up`:** `23.490 →` **`21.674 ms/step`** (**`1.084×`, `487.5 → 528.3 GB/s`**)
- **`moe_down`:** `20.143 → 20.182 ms/step` (unchanged as expected)

---

## 4. Live `8K` HTTP `6×1` Code-Swarm Showcase (`--ctx 12288 --slots 32 --mode balanced --kv q8_0 --server-env B70_HOST_CACHE_MB=256`, `err=0, faults=0`)
| Cell | Prompt (`hit %`) | Out tok/s | Prefill tok/s | TTFT p50/p95 ms | ITL p50/p95 ms |
|---|---|---:|---:|---:|---:|
| **`xeb_6x1_shared`** | `7316` (`74.3%`) | **`1955.0`** | **`102691.5`** | **`4477 / 5806`** | `23.5 / 84.0` |
| **`xeb_6x1_indep`** | `7541` (`0.0%`) | **`828.0`** | **`37418.4`** | **`8584 / 9524`** | `20.9 / 26.0` |
| **`q4g_6x1_shared`** | `7316` (`75.2%`) | **`1801.8`** | **`94316.1`** | **`4786 / 6138`** | `25.1 / 81.4` |
| **`q4g_6x1_indep`** | `7541` (`0.0%`) | **`746.1`** | **`32381.4`** | **`9571 / 10715`** | `21.2 / 24.3` |

---

## 5. Next Wave (Wave-26Z)
- **Track A (`qwen4_tu.o`):** cross-format **`gdn_step` (`7.13 ms/step`, `30` launches on BOTH `XEB` & `Q4G`)** or `hc_down_inject` `32×32` tile (`7.11 ms/step`) or `#632` wide Qwen4 DFlash-2 `Q4_0_P` trunk DPAS.
- **Track B (pure Python):** **`#631`** (`universal_server`: omitted `max_tokens` defaults to `512` instead of context room).
