# MiniCPM-o 5.5 VL-only DSpark Intake & Card-4 Screen (`#776`)

- **Verdict:** **`REQUIRES_NEW_CPP_LOADER_WIRING`** *(zero C++ rebuild performed per dispatch)*
- **Date (UTC):** `2026-12-30T12:27:09Z`
- **Upstream Checkpoint:** `openbmb/MiniCPM-o-5_5-VL-only-DSpark` @ rev `efff87e91521f08351929323db606f89cfd15f85` (`apache-2.0`, VL-only — Text + Vision, **NOT** Duplex/Audio)
- **Pinned Binary SHA-256:** `b56a8655fb9af6987d6558134357b3aab396cba8ce6c895b2a5f72d5e5657143`
- **GPU Tested:** `Card 4` (`0000:a3:00.0`, `Intel Arc Pro B70 32 GiB`, `BMG-G31`), staged `NEO 26.44`
- **Fault Gate:** **`TOTAL_NEW_GPU_FAULTS=0`** (`journalctl -k`: `0`, `stderr`: `0`, `dmesg_fault_delta=null`)
- **Paired JSON:** [`minicpmo55-776-dspark-intake-turind8.json`](minicpmo55-776-dspark-intake-turind8.json)

## 1. Verified Artifact Digests (`efff87e91521f08351929323db606f89cfd15f85`)

| File | Size (bytes) | Full SHA-256 | Check |
|---|---:|---|---|
| `model.safetensors` | `778477434` | `c7a5139309209758c7df8645f5092a14b9315c239deb2851a9c48e0ee6c72f6a` | **EXACT MATCH** |
| `config.json` | `1442` | `b127c38864654c27c58d42386b352d17b42e7be732bf66163e359ffd6dfe7d66` | verified |
| `README.md` | `4725` | `0c5ed585f992832f05a8ca3f8760e062474da8158c6d724c27e726622fa20add` | verified |

## 2. Safetensors Schema & Config Audit

- **Format:** `safetensors` (`6,512 B` header + `778,470,914 B` payload + `8 B` length prefix), **`62` tensors**, **all `BF16`**, **`389,235,457` parameters**.
- **Model:** `Qwen3DSparkModel` (`model_type=qwen3`), `5` full-attention layers, `hidden=2048`, `intermediate=6144`, `heads=8/2` (`GQA 4`), `head_dim=256`, `rope_theta=10000000`, `rms_norm_eps=1e-6`, `vocab_size=248168`, `mask_token_id=248142`, `block_size=15`.
- **DSpark conditioning:** `projector_type=dspark`, `target_layer_ids=[3, 11, 19, 27, 35]` (of `40`), `markov_head_type=vanilla`, `markov_rank=256`, `enable_confidence_head=true`, `confidence_head_with_markov=true`, `confidence_head_alpha=1.0`.
- **Notable tensors:** `fc.weight [2048, 10240]`, `hidden_norm.weight [2048]`, `norm.weight [2048]`, `markov_head.markov_w1.weight [248168, 256]`, `markov_head.markov_w2.weight [248168, 256]`, `confidence_head.proj.weight [1, 2304]`, `confidence_head.proj.bias [1]`.

## 3. Comparison vs Existing Arcane DSpark Loaders

| Field | `#776` MiniCPM-o 5.5 DSpark | `lfm3_dspark_core.hpp` | `deepseek41_dspark_core.hpp` |
|---|---|---|---|
| Container / dtype | `safetensors` `BF16` | `GGUF` `F16` | `GGUF` `BF16`/`F32` |
| Tensor count / layers | `62` / `5` | `62` / `5` | `dflash` block |
| Target tap layers | `[3, 11, 19, 27, 35]` | `[2, 10, 18, 26, 34]` | `[37, 38, 39]` |
| `hidden` / `ff` / `head_dim` | `2048` / `6144` / `256` | `2048` / `6144` / `64` | `5120` / — / — |
| `vocab` / `mask_token_id` | `248168` / `248142` | `128000` / `125017` | `129280` / — |
| `block_size` / `rms_norm_eps` | `15` / `1e-6` | `9` / `1e-5` | `5` / — |

**Required C++ wiring before Card-4 A/B is possible:**
1. `qwen35_graph.hpp`: export 5-layer hidden-state taps at `[3, 11, 19, 27, 35]`.
2. Add or parameterize a DSpark runner (closest to `lfm3_dspark_core.hpp`) for `BF16` safetensors (or offline GGUF conversion), `head_dim=256`, `vocab=248168`, `block_size=15`, `rms_norm_eps=1e-6`.
3. `b70_engine.cpp`: route `qwen35`/`qwen35moe --draft` to DSpark when appropriate (currently hardcoded to `qwen35_mtp.hpp`, `--spec 1..4`).
4. Multimodal guard: permit `--vision` coexistence (VL-only) while rejecting `--audio`/duplex with DSpark.

## 4. Live Card-4 Fail-Closed Compatibility Probes (`0000:a3:00.0`)

| Probe | Exit `rc` | Error | Note |
|---|---:|---|---|
| `--draft model.safetensors` | `1` | `FATAL: Not a valid GGUF file` | Routed to `qwen35-mtp(k=3)`; loaded target on Card 4 first before rejecting non-GGUF magic |
| `--dflash <dspark_dir>` | `1` | `FATAL: --dflash supports only qwen4exp targets (got arch=qwen35moe)` | Failed closed before target load |
| `--draft model.safetensors --spec 15` | `2` | `ERROR: --spec must be 1..4 with qwen35moe MTP (got 15)` | Failed closed at CLI validation |

> **P2 polish note:** Pre-checking GGUF magic on `qwen35moe --draft` before target load would avoid ~9s / ~20 GiB transient VRAM load on invalid `--draft` inputs.

## 5. Fault Gate & Hygiene
- **`total_new_gpu_faults`:** **`0`** (`journalctl -k`: `0`, `stderr`: `0`, `dmesg_fault_delta=null`)
- **JSON strictness:** `allow_nan=False` verified · zero local user or mount path prefixes.
- Downloaded scratch directory cleaned up after audit.

