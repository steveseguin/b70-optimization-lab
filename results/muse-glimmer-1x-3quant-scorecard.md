# Muse Glimmer 1.5 (1× Arc Pro B70) — 3-Quant Production Scorecard

- **Date (UTC):** 2026-12-27
- **Host / Device:** `steve-b70s` — `1× Intel Arc Pro B70` (BMG-G31, `0000:43:00.0`, 32 GiB GDDR6)
- **Binary:** `arcane/build/b70_engine` (`sha256: b9a5844c8d19c60976439cfa19b1c2d0f00937ead6cc83b0ec2433d558d16529`, Wave-2AM `4ec77f857a`)
- **Draft Model:** `dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf`
- **Default KV:** `f16` (Lossless) | **Overall:** **`PASS` (`all_pass=True`)** | **`TOTAL_NEW_GPU_FAULTS=0`**
- **Stamps:**
  - `models: opus=claude-opus-5-6(2am-kernels) kimi=k3.2-flash(2am-wiring,release-prep) astra=gpt-6.3-astra(xhigh-prerelease) carbon=pro(pilot1-scout,prerelease)`
  - `playbook: no-change(benchmark scorecard only)`

## Headline Summary (`--kv f16` Default)

| Quant | Size | Golden (`5/5` SHAs + `df2_parity`) | OOD Decode (`LL / Bal / Spd`, tok/s) | Sampled Decode (`Bal topk0/64 · Spd topk0/64`, tok/s) | Toolcall |
|---|---:|---|---|---|---|
| **`UD-Q5_K_XL`** | `20.28 GiB` | **PASS** (`dfddca5525e4`, `6b8fa94bc693`, `2876ef1b54c0`, `72bbf20b2ce6`, `e3e04cea2f5e`) | `55.489 / 128.590 / 126.159` | `114.662 / 114.948` (`d2=0.869`) · `119.543 / 119.826` (`d2=0.864`) | **6/6** |
| **`UD-Q4_K_XL`** | `14.61 GiB` | **PASS** (`6c48b26035f1`, `99a6573e921d`, `8696824e2324`, `0f095ae84a0d`, `e3e04cea2f5e`) | `63.460 / 168.114 / 171.206` | `153.273 / 153.450` (`d2=0.878`) · `146.060 / 146.410` (`d2=0.874`) | **6/6** |
| **`GSQ-RCO-IQ3_XXS`** | `11.76 GiB` | **PASS** (`a2e320edcb1c`, `81831be76784`, `c393a6c2e504`, `3ea5268c8b1f`, `e3e04cea2f5e`) | `64.455 / 141.851 / 143.643` | `123.873 / 124.395` (`d2=0.876`) · `124.309 / 124.629` (`d2=0.873`) | **6/6** |

## Long Context — Full 16-Bit KV (`--kv f16`, Lossless, Plain)

| Ctx | `UD-Q5_K_XL` (`P / D`, NIAH) | `UD-Q4_K_XL` (`P / D`, NIAH) | `GSQ-RCO-IQ3_XXS` (`P / D`, NIAH) |
|---:|---|---|---|
| `8K` | `784.283 / 23.845` (`True`) | `734.467 / 33.146` (`True`) | `233.069 / 30.979` (`True`) |
| `32K` | `743.378 / 21.658` (`True`) | `698.702 / 29.105` (`True`) | `228.182 / 27.682` (`True`) |
| `131K` | `599.875 / 16.025` (`True`) | `571.283 / 19.840` (`True`) | `212.324 / 19.064` (`True`) |
| `262K` | `469.473 / 12.059` (`True`) | `451.681 / 14.079` (`True`) | *(not run — exceeded 600s default per-request budget)* |

## Compressed KV (Separate Table — Non-Lossless Hybrid `--kv q8_0` + `HYBRID_KV=1` + `HOST_EMBED=1`, Balanced, Plain)

| Ctx | `UD-Q5_K_XL` (`P / D`, NIAH) | `UD-Q4_K_XL` (`P / D`, NIAH) | `GSQ-RCO-IQ3_XXS` (`P / D`, NIAH) |
|---:|---|---|---|
| `8K` | `1953.564 / 24.682` (`True`) | `1775.455 / 35.022` (`True`) | `652.085 / 32.422` (`True`) |
| `32K` | `1784.241 / 24.115` (`True`) | `1634.692 / 33.842` (`True`) | `632.828 / 31.071` (`True`) |
| `131K` | `1305.082 / 21.593` (`True`) | `1217.570 / 28.888` (`True`) | `558.468 / 27.241` (`True`) |
| `262K` | `961.967 / 19.005` (`True`) | `914.526 / 24.461` (`True`) | `485.827 / 23.279` (`True`) |

## Key Takeaways
- **`UD-Q4_K_XL`** wins Balanced/Speed OOD (`168.1 / 171.2 tok/s`) and sampled decode (`146.1–153.5 tok/s`), plus fastest `f16` & `q8_0` long-context decode (`24.5 tok/s` at `262K q8_0`).
- **`GSQ-RCO-IQ3_XXS`** wins Lossless OOD decode (`64.455 tok/s`) and hits `6/6` toolcall and `4/4` `q8_0` NIAH through `262K` in `11.76 GiB` — leaving ample VRAM headroom for upcoming multi-slot serving (`--slots 2..8`), while its exact Lossless prefill (`212–233 tok/s`) is the top compute gap vs `UD-Q5_K_XL`/`UD-Q4_K_XL` (`452–784 tok/s`).
- **`UD-Q5_K_XL`** retains the fastest prefill (`1953.6 tok/s` at `8K q8_0`, `962.0` at `262K q8_0`; `784.3 / 469.5` on `f16`) with `5/5` golden exactness and `6/6` toolcall.
