# Wave 9 Receipt — `steve-b70s` (`M2` + `K15` Oracles, Mounted GGUF Audit, K1 `16K` Phase-2 Baseline, Native FP16 LoomKV, `I2` Spec Promotion)

- **Wave ID:** `steve-b70s-wave9-m2-k15-k1-phase2-baseline-fp16-loomkv`
- **Date:** 2027-01-02 (UTC)
- **Host:** `steve-b70s` (`4× Intel Arc Pro B70`, `8086:E223`, `BMG-G31`, `driver 1.18.40734+11`, `115 GiB` RAM, `/` `64G` free, `/mnt/raid-models` `3.1T` free)
- **Base commit:** `ed917334e2`
- **models:** `opus=none(wave8-8a-used)` `kimi=k3.2-flash(high,9a-oracles)` `astra=none(wave8-iga-used)` `carbon=gemini-4-carbon-pro(ro-audit+delta-verifier)`
- **`b70_engine` binary:** unchanged (`e51d438136f60a9bf001558c5c9729d3276ebcb0e995494460eeb25b534151d4`) — zero edits to `arcane/src/**`, existing `arcane/include/**`, `deepseek41_*`, `mla_moe_tu.cpp`, `hybrid/`, `universal_server.py`, or `b70_engine.cpp`
- **GPU Faults:** `xe` reset/hang/fault count `162 -> 162` (**`DELTA=0`**)

---

## Track 9A — `M2` (`gguf_m2_compat_oracle_ref`) & `K15` (`kvqsa_routing_ref`) Pure-Host Oracles + Mounted GGUF Audit

### 1. Vendored Pure-Host MIT-0 Oracles
- **Headers (`arcane/include/runtime/`):** `gguf_m2_compat.h`, `kvqsa_routing.h` (verbatim, `extern "C"`, zero deps).
- **Oracles & docs (`arcane/tests/ref_oracles/`):** `gguf_m2_compat/{gguf_m2_compat.c,test_gguf_m2_compat.c,README.md}`, `kvqsa_routing/{kvqsa_routing.c,test_kvqsa_routing.c,README.md}`.
- **Runner (`arcane/tests/test_wave9_ref_oracles.py`):** **`Ran 5 tests in 7.931s — OK`**
  - `nm -u` zero-heap on both `.o`s; `kvqsa_routing.c` with `-fno-stack-protector` has **zero** undefined external symbols.
  - ASan+UBSan `-std=c99 -O2 -Wall -Wextra -Werror -Wpedantic -Wshadow -ffp-contract=off` suites pass (`M2`: `8/8` / `262,186` assertions; `K15`: `8/8` / `1,239,383` assertions).
  - C++20 `-I arcane/include` header + `extern "C"` link/run smoke pass.
  - `K15 kvq_eval_gate` strictly OFF at `ctx_len=32768` (`KVQ_GATE_OFF_CTX_BELOW_128K`) even with `host_kv_active=1 & gpu_kv_1m_opt_in=1`; rejects `p_recent_tokens=2047` and `4097` (`KVQ_ERR_INVALID_P_RECENT`).
  - `M2 PTQ1_0 (143)` returns `GM2_ERR_ASSUMED_LAYOUT_BLOCKED` when `allow_assumed_layout=0`.
- **TU hygiene:** `python3 tools/analyze_arcane_tu_coupling.py --check` → **`RC=0` (`0` boundary violations)**.

### 2. Live M2 Header Audit Across 7 Mounted GGUFs (`/mnt/raid-models/models/`)

| Model | Arch | Blocks | Tensors | `nd==4` | Special (`24/30/34/35/39/40/42/143`) | `bf16_cliffs` | Gate/Up Mismatches | Notes |
| :--- | :--- | ---: | ---: | ---: | :--- | ---: | ---: | :--- |
| `gemma-4-26B-A4B-it-UD-Q4_K_M.gguf` | `gemma4` | `30` | `658` | `0` | `{}` (`Q5_1=29`) | `0` | `0` | `Q5_1=29` validates Wave 6 `Q5_1` support |
| `gemma-4-E4B-it-Q4_K_M.gguf` | `gemma4` | `42` | `720` | `0` | `{'BF16': 1}` | `0` | `0` | `per_layer_model_proj.weight (2560, 10752)` |
| `Devstral-Small-2-24B-UD-Q4_K_XL.gguf` | `mistral3` | `40` | `363` | `0` | `{}` (`IQ4_XS=20`) | `0` | `0` | Clean |
| `MiniCPM-o-5_5-Q4_K_M.gguf` | `qwen35moe` | `40` | `733` | `0` | `{}` | `0` | `0` | Missing `rope.section_order` (`[11,11,10,0]`) |
| `Qwen3-4B-Q4_K_M.gguf` | `qwen3` | `36` | `398` | `0` | `{}` | `0` | `0` | Clean |
| **`Agent-Venus-35BA3B-IQ2_S.gguf`** | `qwen4exp` | `41` | `912` | **`912`** | **`{'BF16': 24}`** | `0` | **`11`** | `blk.*` `IQ2_XS`/`IQ3_S` `(2048,512,256,1)`; `BF16` HC/indexer projs |
| **`ajax-base-Q4_K_M.gguf`** | `qwen35` | `33` | `442` | **`442`** | `{}` | `0` | `0` | All `nd==4`; missing `rope.section_order` (`[11,11,10,0]`) |

---

## Track 9B — K1 `Gemma-4 26B-A4B` `16K` Cold-Arrival Baseline Stall (Honest Phase 1 vs Phase 2 Scope)

- **Critical scope honesty (`arcane/src/models/gemma4_graph.hpp:2390,3936`):** K1 is currently **Phase 1 ONLY** — *"Nothing runs between two slices yet: the output is bit-identical to N = 0"*, and `!wide` disables `B70_PREFILL_LAYER_SLICE` when `slots > 1`. A concurrent multi-slot `SLICE=2 vs 0` run cannot produce a p99 TBT drop until **K1 Phase 2** wires inter-slice decode interleaving via `prefill_slice_scheduler.hpp`.
- **Measured `16K` baseline blocking time vs steady decode TBT (`gemma-4-26B-A4B-it-UD-Q4_K_M.gguf`, `--ctx 20480 --slots 1 --mode lossless --kv f16`, Card 0):**

| Setting | Steady Decode TBT (`n=31`, min / p50 / p99 / max ms) | `16K` Cold Prefill (`@@FED` ms / tok/s) | Wall / `p50` TBT | First Token |
| :--- | :---: | :---: | ---: | ---: |
| `slice=0` | `12.63 / 12.85 / 55.26 / 72.77` | `38,373.27 ms` (`427.0 tok/s`) | **`2,985×`** | `26870` |
| `slice=2` (`15` slices, `stash=2.75 MiB`) | `12.63 / 12.83 / 49.51 / 65.13` | `38,193.05 ms` (`429.0 tok/s`) | **`2,977×`** | `26870` (`ndiff=0`) |

- **Phase 2 target:** Interleaving 1 decode step at each `2`-layer boundary cuts worst-case blocking from `~38.2 s` (`2,977×` TBT) down to `~2.55 s` (`~199×` TBT, **`~15×` lower**).

---

## Track 9C — Native FP16-Exponent LoomKV Feasibility on Real `75.5 MB` B70 `Qwen3-4B` KV + `I2` Spec Promotion

### 1. Real B70 `Qwen3-4B` FP16 KV (`512` pos, `36` layers, `kv_dim=1024`, `75,497,472 B`, `0`-ULP FP16 roundtrip, `err=0`, `fb=0`)

| Tile | Slice | `avg_uniq` (`/64`) | `6b-SG16-3b` (wire / pay) | Pri / Sec / Esc | `6b-4b` wire | `5b-exp-3b` wire | vs `BF16` TS | vs `RAW_FP16` |
| :--- | :--- | ---: | :---: | :---: | ---: | ---: | ---: | ---: |
| `128x128` | ALL K | `35.5` | `0.8966× / 0.8941×` | `70.07% / 23.15% / 6.77%` | `0.8978×` | `0.8910×` | `0.7067×` | `1.0024×` |
| `128x128` | ALL V | `31.8` | `0.8708× / 0.8683×` | `77.06% / 19.56% / 3.38%` | `0.8872×` | `0.8841×` | `0.6993×` | `1.0024×` |
| `128x128` | **ALL K+V** | `33.6` | **`0.8837× / 0.8812×`** | `73.56% / 21.36% / 5.08%` | `0.8925×` | `0.8875×` | `0.7030×` | `1.0024×` |
| `512x128` | ALL K | `38.5` | `0.8950× / 0.8944×` | `69.95% / 23.24% / 6.81%` | `0.8961×` | `0.8891×` | `0.7049×` | `1.0006×` |
| `512x128` | ALL V | `34.1` | `0.8693× / 0.8687×` | `76.89% / 19.69% / 3.42%` | `0.8855×` | `0.8822×` | `0.6975×` | `1.0006×` |
| `512x128` | **ALL K+V** | `36.3` | **`0.8822× / 0.8815×`** | `73.42% / 21.46% / 5.11%` | `0.8908×` | `0.8857×` | `0.7012×` | `1.0006×` |

- **Takeaway:** Separating FP16 `sign+exp` (6 bits) from verbatim `mant[9:0]` (10 bits, floor `13/16 = 0.8125×`) eliminates Wave 8's `100%` raw fallback and yields **`11.8%` lossless FP16 savings** (`0.8822×` wire, `fb=0`, `err=0`), versus **`~29.9%` (`0.7012×`)** for BF16 TileStream (floor `11/16 = 0.6875×`).

### 2. `I2` Normative Spec Docs Updated (Both Copies Consistent)
- Updated `docs/xmx_ftz_tf32_numerics_spec.md` and `arcane/tests/ref_oracles/ikc_numerics/xmx_ftz_tf32_numerics_spec.md` (§1.2, §2.2, §5):
  - Replaced stale unqualified `"BF16/TF32 always FTZ"` & `"FP16 DPAS preserves subnormal inputs; c still FTZs"` prose with the verified Wave 8 `BMG-G31` (`8086:E223`) receipt.
  - Added the `icpx 2026.3` functor `add_ir_attributes_function` trap warning (`cr0.0 = 0x400004C0` byte-identical; use lambda `fp_control<>` and verify with `libiga64` or scalar denorm probe) and `ocloc 26.44` `-fno-fast-math` flag note.
  - Closed open item #1 (`[UNVERIFIED]` → **DONE Wave 8 `ed917334e2`**).

## Audits
- **Carbon Pro audit (`a4e546f3`):** `0 P0, 1 P1, 6 P2` — P1 (stale contradictory §1.2/§2.2/§5 claims in both spec docs) + P2-1..P2-4 (`Max 1550` citation, copy drift, abbreviated P1/P5 hex, explicit `denorm_ftz` wording) **ALL fixed**. Minor non-blocking test P2s (`test_wave9_ref_oracles.py:18-25,96-101,238-272,291-322`) documented.
