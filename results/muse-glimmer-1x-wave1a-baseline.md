# Muse Glimmer 1.5 30B (`1× Arc Pro B70`) — Wave-1A Ground-Truth Baseline

- **Host:** `steve-b70s` (`1× Intel Arc Pro B70`, `0000:43:00.0`, BMG-G31, 32 GiB VRAM, 117 GiB RAM, kernel `7.0.0-56-generic`, GuC `70.83.0`, NEO/ocloc `26.44.40734.11`, oneAPI `2026.3` runtime)
- **Model:** `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`15,686,273,440` B, captured file SHA-256 prefix `ded20b3bb3e9...`; quantized INT4 `Q4_K` checkpoint, not full-precision) + `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`1,883,980,192` B, captured file SHA-256 prefix `f60ab6dee108...`)
- **Engine:** Retained Wave-29A `arcane/build/b70_engine` binary (full SHA-256 `49cac9ab771555674d6cd32ac6e42d4d2e703303fe1d82abbe136ee97b64e8f2`, `VNNI packed matrices: 417`, `DFlash-2 VNNI: 36`), run from Wave-29B checkout `89dad88215` (not a newly built Wave-29B binary)
- **Settings:** `--card 0 --ctx 8192 --slots 1 --kv f16 --gen 256 --spec 0` (raw `--spec 0` = auto/default; effective runtime speculation reported by `@@READY` below), `B70_HOST_CACHE=0`, prompts `code`/`math`/`prose` from `arcane/tests/arcane_probe.py` (three capped 256-token parity prompts, not a general-task correctness benchmark), `P2048`/`P4096` prefill
- **Health:** `TOTAL_NEW_GPU_FAULTS=0`

## Baseline Results (`1× B70`, `--kv f16`)

| Arm | VRAM | Decode Mean (`f100`) | Code / Math / Prose (tok/s) | `P2048` (tok/s) | `P4096` (tok/s) | Oracle Match (`code/math/prose`) |
|---|---:|---:|---|---:|---:|---|
| Plain Lossless | `14.31 GiB` | `32.38` (`32.38`) | `32.17 / 32.51 / 32.45` | `703.26` | `668.73` | **3/3** (golden) |
| Plain Balanced | `14.31 GiB` | `32.33` (`32.29`) | `32.08 / 32.47 / 32.45` | `699.57` | `664.81` | **3/3** |
| Plain Speed | `14.31 GiB` | `32.31` (`32.30`) | `32.10 / 32.44 / 32.40` | `903.00` | `850.26` | 2/3 (`prose` differs) |
| **DF2 Lossless** (`@@READY`: `mtp=3`, `mtp_adaptive=0`, raw `--spec 0`) | `16.09 GiB` | **`55.11`** (`58.75`) | `56.32 / 64.86 / 44.16` | `648.99` | `641.04` | **3/3** |
| **DF2 Balanced** (`@@READY`: `mtp=6`, `mtp_adaptive=1`, DDTree `3..15`, raw `--spec 0`) | `16.09 GiB` | **`90.55`** (`115.68`) | `82.62 / 126.44 / 62.59` | `691.62` | `661.18` | **3/3** |
| **DF2 Speed** (`@@READY`: `mtp=15`, `mtp_adaptive=0`, raw `--spec 0`) | `16.09 GiB` | **`119.75`** (`164.88`) | `113.11 / 174.76 / 71.39` | `886.67` | `838.89` | **3/3** |

## Golden Lossless Token SHA-256 Oracle
- `code`: `6c48b26035f145e06ce83f3193dc12364476f4b0e5e0fdf2bfc96a37896e84ae`
- `math`: `99a6573e921d458211a9829b94a2e863af67683cff1b8859591015a80e79bf0d`
- `prose`: `8696824e2324cc2526129895bf91b7b235629c1eed98ed1c6de12a8bbe077a30`

## Profiler & Design Scout Findings
- `B70_PROF=1` confirmed `muse_glimmer_graph.hpp` emits events via `prof_emit(...)` without an active `ProfScope`/`prof_report()` (will add opt-in scope in Wave-1B/1C).
- DFlash-2 64-tok `code` acceptance: Balanced `8` steps (`71` guessed, `55` kept, `tree_branch_hits=1`); Speed `7` steps (`72` guessed, `56` kept, `tree_branch_hits=1`).
- **Biggest levers (strictly `muse_tu.o` ONLY, `0 B` extra weight VRAM):**
  1. **Native Xe2 `s8 × s8` XMX DPAS** directly on `PackedUniformQ4KTile16x256` (`2,176 B`, uniform `d`/`neg_min` per 256-K block → `4.0×` fewer XMX cycles vs BF16-2p, `2.0×` vs BF16-1p, 1-op unpack from `load_q_grp_2d`) + fused `PrefillGateUpSwiglu` (`-4.06 GiB/chunk` DRAM traffic).
  2. **`0-ULP` Lossless fusions:** DFlash-2 `qkv` (`project3`), NeoX `normalize`, `Conv<true>+rmsnorm` (`-29` launches/step); greedy `lm_head` softcap+argmax (`-24.7 MiB/step` at `M=16`); `M=9..16` single-pass SIMT & split-K attention (`104 → 208` launch overflow fix).
  3. **`kPrefill` `256 → 512`** (`-49.8 GiB` weight DRAM reads per `P2048`) + `mul_sigmoid_gate → quant` fusion + `1× B70` DDTree retuning.
