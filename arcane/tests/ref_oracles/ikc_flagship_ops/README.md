# IKC v2 Flagship Operator Blueprints (`MIT-0`, BACKLOG `I6`)

Pure freestanding ISO C99 reference math, fail-closed validation, negative-control tests, and deterministic `.ikcvec` v2 binary packs (`< 1.5 MiB` total) for all five BACKLOG `I6` frontier operators:

1. **`IKC-GDN`** (`pack_id = 4`, `vectors/gdn_v2.ikcvec`) — Gated DeltaNet causal `conv1d`+SiLU, L2-normalized Q/K, exact chunkwise WY prefill (`T = (I + M)^{-1}`), sequential `M = 1` recurrence, exact snapshot/restore speculative tree-verify rollback, and GGUF V-head 128-block grouped ↔ tiled permutation contract.
2. **`IKC-MLA`** (`pack_id = 7`, `vectors/mla_v2.ikcvec`) — Multi-Head Latent Attention absorbed (decode) vs materialized (prefill) FP64 equivalence, deterministic block-4 `top-512` (`128` blocks) sparse selector with canonical tie-breaking, and paged KV poisoned tail-page sentinel guard (`0x7FC01234u`).
3. **`IKC-GEMMA4-SWA-PLE`** (`pack_id = 5`, `vectors/gemma4_swa_ple_v2.ikcvec`) — Hybrid SWA (`head_dim = 256`, circular ring, standard RoPE) and Global (`head_dim = 512`, proportional RoPE) checkpoint save/restore with CRC32C and `shared_kv_src_layer` validation, plus `PLE` `1/sqrt(d)` gating reference with clean `is_ple_host_mapped` metadata flag.
4. **`IKC-LORA-GGUF`** (`pack_id = 6`, `vectors/lora_gguf_v2.ikcvec`) — Shared-input LoRA merge (`W*x + (alpha/r)*B*(A*x)`) vs separate per-slice path equivalence on odd `M = 5` heterogeneous multi-LoRA batches (both FP64 and real GGML `Q4_K` `144 B / 256w` bases), plus mandatory `preserve_flash_attn == 1` contract flag.
5. **`IKC-LOOPED-CDB`** (`pack_id = 8`, `vectors/looped_cdb_v2.ikcvec`) — Looped-depth gated residual recurrence comparing sequential token-by-token evaluation vs Compact-Delta / Continuous Depth-wise Batching (`CDB`) with exact bit-for-bit equality (`max|h_seq - h_cdb| == 0.0`, matching IEEE-754 `uint64_t` bit patterns) plus checkpoint + compact delta replay and cross-loop KV/sparse-index reuse checks.

**License:** `MIT-0` (`SPDX-License-Identifier: MIT-0`).

---

## Architecture & Freestanding Contract

- **Zero heap allocation:** No `malloc`, `calloc`, `realloc`, or `free` anywhere in `ikc_flagship_ops.{h,c}`. All intermediate workspace uses caller-provided buffers sized via `ikc_fop_*_scratch_bytes()`.
- **Zero libc / Zero libm:** `ikc_flagship_ops.{h,c}` includes only freestanding ISO C99 headers (`<limits.h>`, `<stdbool.h>`, `<stddef.h>`, `<stdint.h>`). Elementary FP64 helpers (`sqrt`, `exp`, `ln`, `sin`, `cos`, `sigmoid`, `silu`) and `ikc_fop_mac_f64` (non-FMA) are implemented inline with zero external calls (`nm -u ikc_flagship_ops.o` is completely empty across `-O0`, `-O2`, and `-O3`).
- **Fail-closed safety:** Rejects `NULL` pointers, `NaN`/`+Inf`/`-Inf`, integer overflow, unaligned block/head dims, cyclic tree parents, out-of-bounds page indices, mismatched checkpoint `head_dim` (`256` vs `512`), disabled FlashAttention flags (`preserve_flash_attn != 1`), illegal forward/self KV or sparse reuse, poisoned tail-page reads, reserved non-zero bytes, and CRC32C mismatches.
- **Honest scope (`[MODEL_ASSUMPTION]`):**
  - Synthetic test dimensions, small SWA window sizes (`swa_window = 12` in `gemma4_swa_ple_v2.ikcvec`), and `eps = 1e-6` / L2-norm placement (`eps` inside `sqrt(sum(x^2) + eps)`) are tagged `[MODEL_ASSUMPTION]` blueprint conformance defaults.
  - **No vendor silicon benchmark numbers are claimed or embedded here.** This kit specifies mathematical and ABI contracts only.
  - `gdn_v2.ikcvec` implements the decay-then-delta Yang et al. Gated DeltaNet recurrence: `S_dec = alpha_t * S_{t-1}`, `S_t = S_dec + beta_t * outer(k_t, v_t - S_dec^T * k_t)`, which is algebraically exact with chunkwise WY factorization `T = (I + M)^{-1}`.
  - `.ikcvec` v2 wire format uses magic `"IKCVEC2\0"`, version `2`, little-endian tag `0x01020304u`, 64-byte header, and 64-byte TOC case entries. `header_crc32c` covers all 64 header bytes with bytes `[28..32)` zeroed.

---

## Bug-Catcher & Negative-Control Matrix

| Pack | `pack_id` | Target Bug / Paper | Built-in Negative Control | Expected Fail-Closed Status |
| :--- | :---: | :--- | :--- | :--- |
| `gdn_v2.ikcvec` | `4` | `vllm#53480`, `llama.cpp#24168` | Wrong `v_head_tiled=0` vs tiled `Dv=128` golden; dirty `0xA5A55A5A` scratch rerun; positive `log_alpha`; cyclic tree parent; CRC-tampered snapshot | `IKC_FOP_ERR_TOLERANCE` (`max_abs > 0.1`), `IKC_FOP_ERR_INVALID_ARG`, `IKC_FOP_ERR_OOB_INDEX`, `IKC_FOP_ERR_CRC_MISMATCH` |
| `mla_v2.ikcvec` | `7` | `FlashInfer#6741`, `#6860`, `#6861` | Unmasked poisoned tail page (`enforce_tail_mask=0`, `0x7FC01234u`); OOB `page_table[1]=99`; non-multiple-of-4 `top_k_tokens=513` | `IKC_FOP_ERR_POISON_LEAK`, `IKC_FOP_ERR_OOB_INDEX`, `IKC_FOP_ERR_BAD_ALIGN` |
| `gemma4_swa_ple_v2.ikcvec` | `5` | `llama.cpp#21769`, `#22527`, `#21468`, `mlx-lm#1123` | Restore `head_dim=512` checkpoint into `head_dim=256` SWA cache; self-ref `shared_kv_src_layer`; corrupt CRC; invalid `is_ple_host_mapped=2`; dropped `1/sqrt(hidden_dim)` PLE scale | `IKC_FOP_ERR_CKPT_MISMATCH`, `IKC_FOP_ERR_CONTRACT_VIOLATION`, `IKC_FOP_ERR_CRC_MISMATCH`, `IKC_FOP_ERR_INVALID_ARG`, `IKC_FOP_ERR_TOLERANCE` |
| `lora_gguf_v2.ikcvec` | `6` | `ik_llama.cpp#2867` | `preserve_flash_attn=0`; unaligned `Q4_K` `in_k=192`; missing `/rank` scale; NaN FP16 `d` scale inside `Q4_K` block | `IKC_FOP_ERR_CONTRACT_VIOLATION`, `IKC_FOP_ERR_BAD_ALIGN`, `IKC_FOP_ERR_TOLERANCE`, `IKC_FOP_ERR_NONFINITE` |
| `looped_cdb_v2.ikcvec` | `8` | `CDB arXiv:2410.20672`, `FlashLoop arXiv:2609.29812` | Illegal self KV reuse (`1 -> 1`); 1-ULP perturbation breaks `max|h_seq - h_cdb| == 0.0` bit-exact gate | `IKC_FOP_ERR_CONTRACT_VIOLATION`, `IKC_FOP_ERR_TOLERANCE` |

---

## Verification Commands

```bash
# 1. Regenerate deterministic .ikcvec v2 packs + manifest.json (uses temp dir; leaves no binaries)
python3 gen_vectors.py

# 2. Build & run test suite under GCC ASan+UBSan at -O0, -O2, -O3 + freestanding nm -u audit
for opt in -O0 -O2 -O3; do
  gcc -std=c99 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror -ffp-contract=off \
      -fsanitize=address,undefined "$opt" \
      ikc_flagship_ops.c test_ikc_flagship_ops.c -lm -o /tmp/test_ikc_fop
  /tmp/test_ikc_fop vectors
  gcc -std=c99 -ffreestanding -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror \
      -ffp-contract=off "$opt" -c ikc_flagship_ops.c -o /tmp/ikc_fop.o
  test -z "$(nm -u /tmp/ikc_fop.o)"
done

# 3. C++17 header compatibility + link check
printf '#include "ikc_flagship_ops.h"\nint main(){return IKC_FOP_OK;}\n' \
  | g++ -std=c++17 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Werror -I. -x c++ - /tmp/ikc_fop.o -o /tmp/chk_fop_cpp
/tmp/chk_fop_cpp
rm -f /tmp/test_ikc_fop /tmp/ikc_fop.o /tmp/chk_fop_cpp
```

## Pack Contents

- `ikc_flagship_ops.h` — Public freestanding ISO C99 MIT-0 API, constants, structs, and `[MODEL_ASSUMPTION]` docs.
- `ikc_flagship_ops.c` — Pure freestanding ISO C99 implementation (zero heap, zero libc, zero libm).
- `test_ikc_flagship_ops.c` — Conformance, `libm` math accuracy, poisoning, determinism, and negative-control harness.
- `gen_vectors.py` — Stdlib-only Python 3 deterministic `.ikcvec` v2 pack generator.
- `vectors/` — `gdn_v2.ikcvec`, `mla_v2.ikcvec`, `gemma4_swa_ple_v2.ikcvec`, `lora_gguf_v2.ikcvec`, `looped_cdb_v2.ikcvec`, and `manifest.json` (`< 1.5 MiB` total).
- `README.md` — This document.
