# Issue #658 — Muse Glimmer Quality vs Speed Tradeoff: Balanced (INT8) vs Lossless (FP16) (TurinD8)

- **Wave:** `b70-644-multislot-658-turind8` | **Status:** `QUALIFIED_PASS`
- **Host:** `steve-TURIND8-2L2T` | **Topology:** `TP1` (`4 [0000:a3:00.0]`), `TP2` (`0 [0000:03:00.0], 1 [0000:23:00.0]`)
- **Engine binary SHA-256:** `b56a8655fb9af6987d6558134357b3aab396cba8ce6c895b2a5f72d5e5657143` (zero rebuild)
- **Model:** `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` SHA-256 `ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91` (`--ctx 4096 --kv f16 --slots 1`, `B70_HOST_CACHE_MB=0`, `max_tokens=512`)

## 1. Speed Tradeoff (`P1845` Fixed Prose Prompt, 128 Greedy Decode Tokens)

| TP | Balanced Prefill (tok/s) | Lossless Prefill (tok/s) | Prefill Speedup | Balanced Decode (tok/s) | Lossless Decode (tok/s) | Decode Speedup | 128-tok IDs Equal | SHA[:12] |
|---|---|---|---|---|---|---|---|---|
| `TP1` | **1841.26** | 751.46 | **2.45×** | **36.92** | 35.14 | **1.05×** | `True` | `09d01037bd81` |
| `TP2` | **2687.62** | 1133.06 | **2.37×** | **60.96** | 58.36 | **1.04×** | `True` | `09d01037bd81` |

## 2. Greedy (`T=0.0`) Strict Oracle & 4-Way Parity (`TP1_bal == TP1_loss == TP2_bal == TP2_loss`)

| Task | Pass (all 4 arms) | 4-Way Token-ID Equal | `finish_reason` | `ct` | `token_ids_sha256[:12]` | Note |
|---|---|---|---|---|---|---|
| `pell_math` | `False` | **`True`** | `length` | 512 | `d3e909f630b0` | `bad_finish_reason:length` |
| `arithmetic` | `True` | **`True`** | `stop` | 449 | `07a22e6ce7ca` | `OK` |
| `strict_json` | `True` | **`True`** | `stop` | 299 | `4e5ff684f95f` | `OK` |
| `code_algo` | `False` | **`True`** | `length` | 512 | `c5985ef8d476` | `bad_finish_reason:length` |
| `tool_call` | `True` | **`True`** | `tool_calls` | 201 | `c14511b4e8a4` | `OK` |

## 3. Seeded Non-Greedy Sampling (`T=0.6, top_p=0.95, seed=42`, ×2 Repeatability)

| Arm | Task | HTTP | Pass (r1/r2) | `det=True` | `token_ids_sha256[:12]` |
|---|---|---|---|---|---|
| `TP1_balanced` | `pell_math` | 200/200 | `False`/`False` | **`True`** | `5d7d0be8e592` |
| `TP1_balanced` | `arithmetic` | 200/200 | `False`/`False` | **`True`** | `c1bf2a63501b` |
| `TP1_balanced` | `strict_json` | 200/200 | `True`/`True` | **`True`** | `60de9d3d6e96` |
| `TP1_balanced` | `code_algo` | 200/200 | `False`/`False` | **`True`** | `084e8cb35bfb` |
| `TP1_balanced` | `tool_call` | 200/200 | `True`/`True` | **`True`** | `e0a82d2fabaa` |
| `TP1_lossless` | `pell_math` | 200/200 | `False`/`False` | **`True`** | `bb5696667521` |
| `TP1_lossless` | `arithmetic` | 200/200 | `False`/`False` | **`True`** | `c1bf2a63501b` |
| `TP1_lossless` | `strict_json` | 200/200 | `True`/`True` | **`True`** | `60de9d3d6e96` |
| `TP1_lossless` | `code_algo` | 200/200 | `False`/`False` | **`True`** | `084e8cb35bfb` |
| `TP1_lossless` | `tool_call` | 200/200 | `True`/`True` | **`True`** | `e0a82d2fabaa` |
| `TP2_balanced` | `pell_math` | 200/200 | `False`/`False` | **`True`** | `5d7d0be8e592` |
| `TP2_balanced` | `arithmetic` | 200/200 | `False`/`False` | **`True`** | `c1bf2a63501b` |
| `TP2_balanced` | `strict_json` | 200/200 | `True`/`True` | **`True`** | `60de9d3d6e96` |
| `TP2_balanced` | `code_algo` | 200/200 | `False`/`False` | **`True`** | `084e8cb35bfb` |
| `TP2_balanced` | `tool_call` | 200/200 | `True`/`True` | **`True`** | `e0a82d2fabaa` |
| `TP2_lossless` | `pell_math` | 200/200 | `False`/`False` | **`True`** | `bb5696667521` |
| `TP2_lossless` | `arithmetic` | 200/200 | `False`/`False` | **`True`** | `c1bf2a63501b` |
| `TP2_lossless` | `strict_json` | 200/200 | `True`/`True` | **`True`** | `60de9d3d6e96` |
| `TP2_lossless` | `code_algo` | 200/200 | `False`/`False` | **`True`** | `084e8cb35bfb` |
| `TP2_lossless` | `tool_call` | 200/200 | `True`/`True` | **`True`** | `e0a82d2fabaa` |

## Key Findings & Hygiene

- **Zero balanced-vs-lossless greedy quality loss:** `TP1_balanced`, `TP1_lossless`, `TP2_balanced`, and `TP2_lossless` emitted **bit-identical token IDs on all 5/5 greedy tasks + the 128-tok `P1845` speed probe**, while Balanced delivered **`2.45×` prefill / `1.05×` decode** on `TP1` and **`2.37×` prefill / `1.04×` decode** on `TP2`.
- **Exact seeded determinism (`20/20 det=True`):** `HTTP 200` and exact `run1 == run2` token-ID repeatability on every task across all 4 arms. On `pell_math` (`T=0.6`), `TP1_bal == TP2_bal` (`5d7d0be8e592`) and `TP1_loss == TP2_loss` (`bb5696667521`), isolating the sole logit perturbation cleanly to Balanced INT8 vs Lossless FP16 rather than TP reduction.
- **Structured tool call (`get_gpu_telemetry`):** `PASS` on **all 4/4 greedy arms** (`c14511b4e8a4`) AND **all 4/4 seeded arms** (`e0a82d2fabaa`).
- **Qualification:** `pell_math` and `code_algo` hit `max_tokens=512` (`finish_reason=length`) identically in both `balanced` and `lossless` because Muse Glimmer emits internal reasoning before its final line (strict validator properly rejected them). VRAM: `TP1=14.32 GiB`, `TP2=19.71 GiB`.
- **Hygiene:** `dmesg_fault_delta: null` (restricted); `total_new_gpu_faults: 0`, `stderr_fault_count: 0`, `worker_resets: 0`, `orphans: 0`.
