# FITQ 2.0 Normative Conformance & Effective-Bytes Screen (#687 Stage 1)

CPU-only normative conformance gate and effective-bytes / runtime-work screen for **FITQ 2.0** pinned to **`Morrowmake/fitq @ d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8`** (`FORMAT.md`, `check_spec_20.py`, `reader2/fitq_codec.py`, `reader2/fitq_golden.py`), compared against existing Arcane `XeBit4` and GGML `K-quant` paths.

> [!NOTE]
> This is strictly **Stage 1 CPU-only normative conformance & effective-bytes screening** (`arcane/include/kernels/quant/fitq2_conformance.hpp`, Apache-2.0 software / CC-BY-4.0 specification attribution to Morrowmake / FITQ 2.0). Zero changes were made to GGUF, `XeBit4`, `K-quant`, or `Lossless` paths, and **no GPU/B70 hardware speedup is claimed**.

## 1. Normative FITQ 2.0 Code Ladder & Decoder Specification

Pinned commit `d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8` defines **15 unified `fq` trellis codes (`fq0p5`..`fq6`, `0.50`–`6.00 bpw`)** sharing frozen 32-bit wrapping hash constants:
- `K0 = {0xA4B0A0D3, 0x56A38BFB, 0x67BC822D, 0xED744423}`
- `K1 = {0xCA260199, 0xE0A3BAE7, 0x30541CA5, 0x6764AA37}`

Key normative properties verified by `arcane/include/kernels/quant/fitq2_conformance.hpp`:
- **Tile & stream layout:** `16 × 16` (`256`-value) tiles stored in canonical **input-major `[K/16, N/16, W]`** order (`W` `uint32` words/tile = `[coarse][fine]`), plus `packedrow` tables (`d % 32 == 0`; `d % 64 == 0` for `V = 16`, with strict zero-pad validation on coarse and `f_bits == 1`/`3` half-group fine tails).
- **Exact FP32 dequantization:** `w_tilde = ((fp32(q) - fp32(centre)) * fp32(stored_unit)) * fp32(s_row)`. `centre` is immutable per code (`fq4: 28.5`, `fq5: 114.5`, `fq5p5: 97.5`, `fq6: 120.0`); `unit` is stored once per tensor as exact FP32 in `fitq_manifest.json` (decoders MUST use the stored `unit`, never hardcode the informative default); `s_row` is unconditional finite normal FP32 (`4 * N` bytes).
- **Signed-`i8` tensor-core lowering:** For `12` of `15` codes (`fq0p5`..`fq4p5`), `q <= 57 <= 127` is already valid signed `int8_t`. Only `fq5` (`0..229`), `fq5p5` (`0..195`), `fq6` (`0..240`), and `plain8` (`0..255`) require `q_s8 = int8_t(q ^ 0x80)` with `centre - 128.0` in the factored-centre epilogue.
- **Normative Block-128 dynamic INT8 activations (`A8`):** `amax[j] = max(max_i |x_rot[j, i]|, 1e-8f)` **FIRST**, `s_inv[j] = 127.0f / amax[j]`, `a[j, i] = clamp(round_nearest_even(x_rot[j, i] * s_inv[j]), -127, 127)`, `scale[j] = amax[j] / 127.0f` (e.g., `x = 5e-9f -> q = 64, scale = 7.8740160225e-11f = 0x2EAD26C5`). Supports `meta.a8_block_size` (`null` or power-of-2 `>= 16`, `b_a8 = min(a8_block_size, largest_pow2_divisor(K))`), unrotated `A16` (`rot_in == 1`), and exact multi-node TP invariance (`TP | K`, `rot_in | (K/TP)`, `b_a8 | (K/TP)`).
- **Integrity & legacy refusal:** Legacy FITQ `1.0` codes (`t2..t6`) and retired kinds (`plain6`, `int6row`, `packed4row`, `nvfp4`, `mxfp8`) are unconditionally refused. Integrity uses layout-invariant float-free `v2 weights_sha256` (`unit` formatted as 8-char big-endian IEEE-754 hex), `meta.tensor_sha256`, and `meta.signature` (zero synthetic row magic or CRC-32).

## 2. True Effective Bits-Per-Weight (`bpw`) & Container Overhead

For a FITQ 2.0 `packed` linear matrix `[N, K]`, weight streams cost exactly `b` bits/weight and FP32 `s_row` costs exactly `32` bits per output row (`4 * N` bytes), yielding:
$$\text{bpw}_{\text{linear}}(b, K) = b + \frac{32}{K}$$
(`unit` is a single per-tensor FP32 scalar in `fitq_manifest.json`, and `centre` is immutable per code — there is NO per-row unit, centre, or CRC field.)

| Format | Payload `b` | `s_row` Overhead ($K = 6,656$) | Effective `bpw` ($K = 4,096$) | Effective `bpw` ($K = 6,656$) | Effective `bpw` ($K = 19,968$) | vs `Q4_K` (`4.500 bpw`) |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| **FITQ 2.0 `fq0p5`** (`V=16`, `W=4`) | 0.500 | +0.004808 | **0.5078125** | **0.5048077** | **0.50160256** | −88.8% bytes |
| **FITQ 2.0 `fq1`** (`V=8`, `W=8`) | 1.000 | +0.004808 | **1.0078125** | **1.0048077** | **1.00160256** | −77.7% bytes |
| **FITQ 2.0 `fq2`** (`V=4`, `W=16`) | 2.000 | +0.004808 | **2.0078125** | **2.0048077** | **2.00160256** | −55.4% bytes |
| **FITQ 2.0 `fq3`** (`V=4`, `W=24`) | 3.000 | +0.004808 | **3.0078125** | **3.0048077** | **3.00160256** | −33.2% bytes |
| **FITQ 2.0 `fq4`** (`V=4`, `W=32`) | 4.000 | +0.004808 | **4.0078125** | **4.0048077** | **4.00160256** | **−11.0% bytes** |
| **FITQ 2.0 `fq5`** (`V=4`, `W=40`) | 5.000 | +0.004808 | **5.0078125** | **5.0048077** | **5.00160256** | +11.2% (vs `Q5_K` `5.50`: **−9.0%**) |
| **FITQ 2.0 `fq6`** (`V=4`, `W=48`) | 6.000 | +0.004808 | **6.0078125** | **6.0048077** | **6.00160256** | +33.4% (vs `Q6_K` `6.5625`: **−8.5%**) |
| **Arcane `XeBit4`** (16–32 elem group + FP16 scale) | 4.000 | +0.25–0.50 | **4.25–4.50** | **4.25–4.50** | **4.25–4.50** | −5.6% to 0.0% |
| **GGML `Q4_K`** (`144 B / 256 elems`) | 4.000 | +0.5000 | **4.5000** | **4.5000** | **4.5000** | baseline |
| **GGML `Q5_K`** (`176 B / 256 elems`) | 5.000 | +0.5000 | **5.5000** | **5.5000** | **5.5000** | +22.2% |
| **GGML `Q6_K`** (`210 B / 256 elems`) | 6.000 | +0.5625 | **6.5625** | **6.5625** | **6.5625** | +45.8% |
| **GGML `Q8_0`** (`34 B / 32 elems`) | 8.000 | +0.5000 | **8.5000** | **8.5000** | **8.5000** | +88.9% |

### Measured Container / Artifact Overhead (Pinned `vectors_v2` & Large-Model Amortization)
FITQ 2.0 stores weights in standard sharded Hugging Face `.safetensors` files with `256`-byte tensor/header alignment, `16 KiB` (`16,384`-byte) shard tail padding, shared `±1` Hadamard sign bitvectors (`ceil(K/32) * 4` bytes, plus optional `out_signs` iff `rot_out > 1`), `fitq_manifest.json`, and `model.safetensors.index.json`:
- **Pinned `vectors_v2/single`** (tiny 33-tensor test fixture): `1` shard = `32,768 B` (`data_offset = 10,496 B`), `fitq_manifest.json = 15,230 B`, `model.safetensors.index.json = 4,963 B`.
- **Pinned `vectors_v2/sharded`** (same 33 tensors across 4 shards): `4` shards = `65,536 B` (`data_offsets sum = 11,008 B`), `fitq_manifest.json = 15,996 B`, `model.safetensors.index.json = 5,848 B` — identical layout-invariant `weights_sha256` (`7fdcae7b8667a0a3435752005d992deffb71dbf966591b3de7013256742a7862`).
- **Pinned `vectors_v2/e2e_256x512`** (`15` `256 × 512` matrices covering all 15 codes): `1` shard = `737,280 B` (`data_offset = 5,632 B`), `fitq_manifest.json = 9,606 B`, `model.safetensors.index.json = 3,866 B`.
- **Large-model amortization (`30B` dense @ `fq4`, ~`15 GiB` across `4 × 4 GiB` shards):** Per-tensor `256 B` alignment (`<= ~256 B` per non-256B-multiple part), `16 KiB` shard tail pad (`<= 64 KiB` across 4 shards), sign vectors (`~1 bit/col` shared per input activation -> `< 1 MiB` total), and JSON manifest/index (`< 1 MiB` total) add **`< 0.0005 bpw`** (`< 0.01%`) on top of `b + 32 / K`.

## 3. Full Decode + Rotation + Centre-Correction Work vs Existing Arcane Paths

| Runtime Stage | Existing `XeBit4` / `Q4_K` (B70 ESIMD / DPAS) | FITQ 2.0 `fq4` / `fq5` / `fq6` | Key Hardware Risk on Intel Xe2 (`BMG-G31`) |
| --- | --- | --- | --- |
| Bit-unpacking & codebook decode | Byte/nibble aligned (`4`-bit / `8`-bit) straight into VNNI / DPAS tiles | Circular `L`-bit (`24`/`32`) MSB-first coarse window + wrapping `u32` multiply by `K0`/`K1` + nibble folding + planar fine stream (`f_bits` `2`/`3`/`4`) + `sc*c + delta*f` | Independent across steps within a `16 × 16` tile (good SIMD/SIMT parallelism!), unlike serial trellis decoders; `fq5` (`f_bits=3`) 8-step/3-word bitfield unpack and `u32` multiplies add ALU pressure |
| Activation preprocessing | Direct FP16/BF16 load or single-pass INT8 quant | `±1` sign flip + normalized Sylvester FWHT `H_{rot_in} / sqrt(rot_in)` + Block-128 ties-to-even `A8` quant (`amax` floored at `1e-8f`) + `sum_a[b]` | Extra activation pass + barriers before GEMM; must stay fused in SLM on `M=1..8` |
| Signed INT8 XMX dot + epilogue | Direct `DPAS` + scale/min fused | `fq0p5..fq4p5`: direct `s8` (`q <= 57`); `fq5/fq5p5/fq6`: `q ^ 0x80` + factored `(centre - 128) * sum_b(scale[b] * sum_a[b])` + `s_row * stored_unit` | Low epilogue cost once `sum_a[b]` is precomputed in activation quant |
| Memory footprint (`30B` dense weights) | `Q4_K`: `~16.9 GiB` | `fq4`: `~15.0 GiB` (`−1.9 GiB` vs `Q4_K`) | Only a net decode speedup if hash-unpack + FWHT stays hidden under B70's `596.90 GB/s` GDDR6 ceiling |

## 4. Stage 1 Normative Conformance Receipt & Honest Verdict

Verified offline against pinned **`Morrowmake/fitq @ d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8`**:
1. **Upstream independent reference & reproducible C++ `--e2e-dir` cross-check (`reader2/fitq_read.py` + `vectors_v2/e2e_256x512`):**
   - `--vectors-v2 FORMAT.md`: `v2 weights_sha256` PASS (`a8b63ca070f293f2b25ca6b06b44407eb517d11efd519e218ae1449a9db55f57`), `vectors_v2/single` & `vectors_v2/sharded` `33/33` tensors PASS with identical `weights_sha256`, `vectors_v2/e2e_256x512` `15/15` codes PASS (`0` failures).
   - Direct C++ `--e2e-dir` verification built into `arcane/tests/test_fitq2_conformance_687_cpu.cpp` (zero binary weights committed in git): verifies all 5 pinned input SHA-256 digests (`model.safetensors`, `fitq_manifest.json`, `e2e_expected.json`, `e2e_reference.npz`, and `X`) and checks **`15/15` codes bit-exact (`0 ULP`) on both `dot_u8_sha256` and `y_a8_sha256`** (`256 × 512`, `rot_in = 128`, `rot_out = 128`, Block-128 `A8`, signed-`i8` factored-centre GEMV).

   **Pinned `Morrowmake/fitq @ d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8` `vectors_v2/e2e_256x512` Input & Expected Manifest:**
   - `model.safetensors` (`737,280 B`): `d83c162b6b44f898850ec806dab3a68aa011bed8c05b77a38b4e37843db0bb4a`
   - `fitq_manifest.json` (`9,606 B`): `c98be1eae91e28c2fc971c532db83a9fe1ab06939eab50a11ab5a7f92ebc7440`
   - `e2e_expected.json` (`7,003 B`): `c2a3c4c670006881e761cfcb9f8e9485634fede25ec73423c5c84a63f48de072`
   - `e2e_reference.npz` (`399,390 B`): `201878667f99cc86a1ceaabb86dafada717afbde06aabb3b1a29f4928ea5ee5a`
   - `X` (`[4, 512]` `<f4`, `8,192 B` inside `e2e_reference.npz`): `b99c605592692a7cdc67fe4bc2eb84d231e8cdc36499ae99d1f532fb0a6055ff`
   - `weights_sha256`: `997647b13ef4c523aea57bb3fb39a50448f9d41309655968feffe3ddeef5dbd6`

   **Exact Reproducible Command (from a local checkout of `Morrowmake/fitq` at `d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8`):**
   ```bash
   g++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all \
     -Iarcane/include arcane/tests/test_fitq2_conformance_687_cpu.cpp -o /tmp/test_fitq2_687
   python3 -c "import numpy as np; np.load('/path/to/fitq/vectors_v2/e2e_256x512/e2e_reference.npz')['X'].astype('<f4').tofile('/tmp/e2e_X.bin')"
   ASAN_OPTIONS=detect_leaks=1 /tmp/test_fitq2_687 --e2e-dir /path/to/fitq/vectors_v2/e2e_256x512 --e2e-x-bin /tmp/e2e_X.bin
   ```

2. **C++20 conformance suite (`arcane/tests/test_fitq2_conformance_687_cpu.cpp`, GCC & Clang ASan+UBSan `detect_leaks=1`, `-Wall -Wextra -Werror`, `env-check --strict-allowlist` `0` violations — `19,394/19,394` standalone checks PASS; `19,715/19,715` with `--e2e-dir`):**
   - All **15 unified `fq` codes (`fq0p5`..`fq6`)** + unconditional refusal of legacy `t2..t6` and unknown codes + all-zero ring invariant + coarse/fine pad-bit & `V=16` width & unused sign-bit refusals.
   - All **19 official deterministic golden vectors** (`15` full `256`-val tiles + `4` short rings `fq0p5/64`, `fq0p75/192`, `fq1/160`, `fq5p5/128`) verified bit-exact (`0 ULP` on `q` SHA-256 and `w[0..7]`) + planted 1-bit corruption control (`fq5p5` word 0 bit 0 flip diverges loudly).
   - Stored FP32 `unit` preservation, invalid `unit`/`s_row` refusal, exact signed-`i8` (`q ^ 0x80`) factored-centre equivalence + dropped-centre negative control across all 19 vectors, non-square input-major `[K/16, N/16, W]` tile decode, and `packedrow` tail decode.
   - Normative Block-128 `A8` (`x = ±5e-9f -> q = ±64, scale = 0x2EAD26C5`, exact `check_spec_20.py` ties/zero-floor SHA-256, variable `a8_block_size`, unrotated `A16`, Sylvester FWHT E2E parity, multi-node TP compatibility), normative `v2 weights_sha256`, and `b + 32 / K` effective bpw.

**Honest Stage 1 Verdict:** Normative CPU conformance against pinned `Morrowmake/fitq @ d39814ecbb72ffe7cfaeb223f8dd32cb801e76e8` **PASS**; **NO hardware speedup claim**. Any future Stage 2 GPU kernel prototype must prove `0` spills in `.ze_info` and beat existing `XeBit4`/`Q4_K`/`Q6_K` on live B70 ABBA (including full FWHT + A8 quant + hash-decode overhead) before promotion.
