# Muse Glimmer 1.5 30B (`1× Arc Pro B70`) — Wave-2AG Receipt

`models: opus=claude-opus-5-6(impl) kimi=k3.2-flash(receipts) astra=gpt-6.3-astra(high-audit) carbon=pro(scout,audit)`
`playbook: updated(playbook/PATTERNS.md,playbook/ANTI-PATTERNS.md)`

- **Date (UTC):** 2026-12-27
- **Host / GPU:** `steve-b70s`, `1× Intel Arc Pro B70` (BMG-G31, card 0, `32 GiB` GDDR6)
- **Draft (all arms):** `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`, default `kv=f16` (`ctx=8192`, longctx `ctx=8192/32768`), `TOTAL_NEW_GPU_FAULTS=0` across all live runs.
- **Binary sha256 (dual-installed `arcane/build/b70_engine` + `~/.local/bin/b70_engine`):** `2e5dfa71f97f882547e8446d7719e9eda9cec9377541c72133310bb16ebcdeae` (baseline Wave-2AF `e8367faba9f8dc84524ff58edd98db0d46d839f61717b3f84fd6c5bb63a844c9`)
- **Structured results:** `results/muse-glimmer-1x-wave2ag.json` (raw evidence `/tmp/w2ag_suite_q5.json`, `/tmp/w2ag_suite_q5_p2.json`, `/tmp/w2ag_suite_q4.json`, `/tmp/w2ag_q4_extra.json`, `/tmp/w2ag_iq3_probe.json`, `/tmp/w2ag_zeinfo.log`).

## 1. Scope, Build & `.ze_info`

- **Scope:** **`muse_tu.o` ONLY** — `arcane/src/models/muse_glimmer_graph.hpp`, `arcane/src/models/muse_glimmer_dflash.hpp` (`+7` lines `GGML_Q2_0`), plus test/eval files `arcane/tests/test_muse_glimmer_stage1_cpu.cpp` and `arcane/tests/bench_muse_suite.py`.
- **Shipped:**
  - Universal quant admission for heterogeneous GGUF quant mixes (BMG admits `Q2_0` and mixed I-quants; Xe-LPG cleanly rejects `Q2_0`).
  - Drafter `GGML_Q2_0` support (`+7` lines), unlocking DFlash2 on `GSQ-RCO-IQ3_XXS` (`Q2_0=8` tensors).
  - `B70_MUSE_TARGET_CONST_SM=1` default: VNNI tile packing precomputes constant FP32 `s`/`m` terms (`d*s` and `-(dmin*m)`) in exact FP32 (`0-ULP`), with documented `B70_MUSE_TARGET_CONST_SM=0` rollback.
  - `bench_muse_suite.py` `extract_user_reply()`: extracts the final `to=user<|message|>` segment (after `to=self` private reasoning, stripping `<|eom|>`/`<|start|>` terminators) before NIAH/toolcall grading.
- **Build:** `BUILD_RC=0`, `695s`, `7/8` TUs reused (`muse_tu.o` ONLY recompiled); binary sha256 above identical in both install locations.
- **`.ze_info` (vs Wave-2AF):** `images=64`, `kernels=6032 (+0)`, `spills=19 (+0)`, `private=17 (+0)`, `thread_buffer=42 (+0)`, **`new_or_changed=[]`** — zero new or changed kernels, spills or thread buffers.

## 2. Side-by-Side 3-Quant Scorecard (Card 0, `kv=f16` Lossless unless noted)

| Metric | `UD-Q5_K_XL` (`21.78 GB`) | `UD-Q4_K_XL` (`15.69 GB`) | `GSQ-RCO-IQ3_XXS` (14 quant types) |
|---|---:|---:|---:|
| Golden Lossless SHAs | **6/6 exact** (`expected` matched) | **PASS** (own-quant golden) | `plain_det=True` (`f674b5accbd7`/`5df2cb69ccca`/`ff7dd172c108`) |
| DF2 Lossless parity (`math` token IDs) | **`df2_parity=True`** (`df2_ll` sha `41873888adcf`) | **`df2_parity=True`** | **`df2_parity=True`** (`math` sha `5df2cb69ccca` matches plain) |
| Plain LL decode (`code/math/prose`, tok/s) | `25.224 / 25.244 / 25.244` | `36.024 / 36.058 / 36.007` | `6.83 / 6.827 / 6.828` (generic fallback) |
| Plain LL prefill (`P2048`/`P4096`, tok/s) | `838.42 / 820.37` | `766.17 / 751.81` | not run (generic path probe) |
| DF2 LL (`math` g128, tok/s) | `90.013` | `67.301` | **`11.21`** (`1.64x` plain LL) |
| OOD overall mean (`lossless/bal/speed`, tok/s) | `55.514 / 128.584 / 126.175` | `63.423 / 140.375 / 171.192` | `df2_balanced` `7.96` code (`df2_speed` `7.88` code) |
| Sampled (`f16`, `balanced/speed` mean, tok/s) | `114.669` (`d2=0.869`) / `119.552` (`d2=0.864`) | `132.029` (`d2=0.874`) / `146.0` (`d2=0.874`) | not run |
| Longctx NIAH (`f16` `8K/32K`, hit) | **2/2 hit** (`P=791.3/746.1`, `D=23.86/21.70`) | **2/2 hit** (`P=735.3/699.3`, `D=33.15/29.15`) | not run |
| Longctx compressed KV (`q8_0` Balanced — **lossy KV, not headline**) | `8K` `P=1957.4 D=24.66`, `32K` `P=1786.6 D=24.08` (both NIAH hit) | `8K` `P=1665.3 D=33.64`, `32K` `P=1319.4 D=29.53` (both NIAH hit) | not run |
| Toolcall (`json_valid` / `schema_pass`) | **`6/6` / `6/6`** (post-`extract_user_reply`) | **`6/6` / `6/6`** | not run |
| VRAM (`plain / DF2`, GiB) | `20.81 / 22.63` | **`14.37 / 16.19`** | **`12.29 / 14.11`** |
| Load time (`plain` / `DF2`, s) | `7.13` (`target_raw=5.12s`) / `7.83` | **`4.88` / `10.9`** | `2.65–5.77` |
| Suite result | All 5 sections PASS (`golden`/`ood`/`sampled` in run 1, `longctx`/`toolcall` in post-fix run 2) | **`5/5 PASS` in one run** | Probe `PASS`, `faults=0` |

### Exact Golden SHA-12 Sets

| Quant | `code` | `math` | `prose` | `P2048_prose` | `P4096_prose` | `df2_ll` (`math` g128) |
|---|---|---|---|---|---|---|
| `UD-Q5_K_XL` | `dfddca5525e4` | `6b8fa94bc693` | `2876ef1b54c0` | `72bbf20b2ce6` | `e3e04cea2f5e` | `41873888adcf` |
| `UD-Q4_K_XL` | `6c48b26035f1` | `99a6573e921d` | `8696824e2324` | `0f095ae84a0d` | `e3e04cea2f5e` | `580691e9c241` (token-ID prefix exact vs plain `math`; text sha differs because g128 hashes 128 vs 256 tokens) |

## 3. Key Findings

1. **`UD-Q4_K_XL` uniform `Q4_K` VNNI fast path is clean and fast:**
   - Load header: `Q4_K=418` (uniform `Q4_K`), `VNNI packed matrices: 417, const s/m: 417`, `int8 DPAS: balanced p32, speed p256`.
   - `B70_MUSE_TARGET_CONST_SM=1` precomputed `d*s` / `-(dmin*m)` FP32 constants are exact: `df2_parity=True` and `O mode 0/1/0/2/0` sequence **`OMODE_OK=True` with all 5 runs SHA `0abe7f8786bb`** (`35.43/37.49/35.54/37.49/35.60` tok/s). `=0` rollback retained.
   - **`SHADOW_HEAD=0/1/2` is a no-op on `UD-Q4_K_XL`:** because its LM head is uniform `Q4_K` on VNNI, shadow-head modes produce identical output and equal speed (Balanced mean `129.399/129.401/129.369`, Speed mean `154.137/154.118/154.143`, VRAM `16.19` GiB). Shadow head remains a Q5_K/Q6_K-head lever.
2. **`extract_user_reply` fixed a grader bug, not a model regression:**
   - Pre-fix raw grading scored Q5 `toolcall` at `1/6` JSON/schema and longctx `reply_preview` began with ` to=self<|message|>We need answer just code...` (truncated preview hid the final answer).
   - Raw output contains private reasoning (` to=self<|message|>...<|eom|><|start|>assistant to=user<|message|>`) before the real reply. After extracting the final `to=user<|message|>` body, Q5 `longctx` reply is exactly `BLUE-FALCON-7429` (`2/2` f16 NIAH hits) and `toolcall` is **`json_valid=6/6 schema_pass=6/6`**.
3. **`GSQ-RCO-IQ3_XXS` (14 quant types) runs end-to-end with Lossless exactness:**
   - Histogram: `BF16=1, IQ1_M=13, IQ1_S=11, IQ2_S=48, IQ2_XS=22, IQ2_XXS=19, IQ3_S=65, IQ3_XXS=61, IQ4_XS=9, Q2_0=8, Q2_K=23, Q3_K=30, Q4_K=4, Q8_0=104`; `tokenizer.ggml.pre='llama4'`.
   - `plain_det=True`, `df2_parity=True` (Lossless DF2 math tokens match plain Lossless), VRAM `12.29/14.11 GiB`, load `2.65–5.77s`, `faults=0`.
   - Generic decode is only `~6.83 tok/s` plain and `~7.96 tok/s` balanced code (`11.21 tok/s` DF2 LL math). `B70_PROF=1` (`speed`, `wall=1004.445 ms/step`, `7.88 tok/step`) shows why:
     - `gate_up` `495.4 ms` (**`9.7 GB/s`, `1.6%` of peak BW**), `down` `312.0 ms` (`8.6 GB/s`), `qkv_gate` `98.1 ms` (`11.3 GB/s`), `wo` `59.0 ms` (`10.1 GB/s`), `df2_head` `25.9 ms`, `head` `6.2 ms` (`115.9 GB/s`).
     - Versus a **`~19.7 ms` DRAM floor**, this exposes a **massive `~30–40x` Phase-4 Xe2 I-quant kernel upside**. Any Lossless XMX/DPAS I-quant kernel must **not** round activations to int8/q8 — activation rounding breaks `0-ULP` parity and must be guarded out of Lossless mode.

## 4. Audits, Tests & Faults

- **Carbon Pro (`8110220f`):** `PASS_WITH_FIXES` — C++ `0 P0, 0 P1, 4 P2`; `bench_muse_suite.py` `5 P1 + P2s`.
- **Codex Astra 6.3 `high`:** `BLOCK` — `0 P0, 8 P1` (`1` C++, `7` Python), `4 P2`.
- **Fold disposition:** **All Python P1/P2 and C++ P2 fixes folded.** Planning decision kept `B70_MUSE_TARGET_CONST_SM=1` default (proven `0-ULP` FP32 `d*s` / `-(dmin*m)` exact on `UD-Q4_K_XL` via `df2_parity=True` and `O mode 0/1/0/2/0` = `0abe7f8786bb`); `B70_MUSE_TARGET_CONST_SM=0` rollback documented.
- **Tests:**
  - `stage1_cpu`: **BMG PASS** on `UD-Q5_K_XL`, `UD-Q4_K_XL`, `GSQ-RCO-IQ3_XXS`; **Xe-LPG PASS** (`14 proj / 21 embed` admitted, `Q2_0` rejected); **ASan/UBSan PASS**.
  - `2ae_policy_bypass`: **`521/521`**; `2o_ddtree_graft`: **`3082/3082`**.
  - `icpx -fsyntax-only` BMG & Xe-LPG: **0 errors**.
- **Safety:** `TOTAL_NEW_GPU_FAULTS=0` across all live runs; `.ze_info` `new_or_changed=[]`.

## 5. Wave-2AH Handoff (Design Scout `41797301` — already complete)

Target TU/scope per Wave-2AH plan (`muse_tu.o` scope discipline unless expanded):
1. **`GQA16 Q8` `BK=16 -> 32` + shared `M=32` KV stream** — wider inner block and shared KV staging across the GQA group.
2. **`FA2-128 Q8` `i8Q`** — int8 Q operand for the Q8 KV attention path (non-Lossless KV path only; keep FP16 Lossless untouched).
3. **`HostPrefixCache` pinned double-buffered staging DMA** — overlap host-to-device prefix staging transfers with compute.
4. **`vision_epoch` / evicted-picture lookup-leak fix** — bound/clean picture lookup entries on eviction and epoch changes.

Also queued beyond Wave-2AH: Phase-4 Xe2 I-quant kernels for `GSQ-RCO-IQ3_XXS` (`~30–40x` kernel-level upside vs `~19.7 ms` DRAM floor, gated on strict Lossless `0-ULP` activation-rounding guard).
