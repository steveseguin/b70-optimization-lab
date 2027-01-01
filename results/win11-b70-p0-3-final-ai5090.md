# Windows 11 Intel Arc Pro B70 — P0-1 + P0-2 + P0-3 Final Verification (Wave HP-8)

- **Host / GPU:** Windows 11 (`AI-5090`, bare `PATH` without oneAPI), Intel Arc Pro B70 (`BMG-G31`, `31.9 GiB` VRAM, WHQL `32.0.101.9261`)
- **Engine Base Commit:** `07c2f76d39` (P0-1 circular SWA KV ring + P0-2 `WCB` `wc_batch=1` + P0-3 `--version`, Gemma-4 MTP native on circular SWA ring, single-card `--draft`/`--vision` + `--slots > 1`)
- **Model + Drafter:** `gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf` (`26.3 GB`, `Q8_0` KV) + `mtp-gemma-4-26B-A4B-it.gguf` (`461.8 MB`, `k=4`)
- **Launcher Parity:** Lifted single-card `--draft`/`--vision` + `--slots > 1` gates in `arcane/serve/universal_server.py` and `cli/b70_cli/planner.py` (preserving multi-card `TP > 1` and non-eligible arch refusals), locked in `arcane/tests/test_capability_matrix.py` and `cli/test_w16n_vision_cli.py`.

## 1. Bare-PATH `--version` Check

- `arcane.exe --version`: `rc=0`, stdout=`Arcane v2.10-universal`
- `b70_engine.exe --version`: `rc=0`, stdout=`Arcane v2.10-universal`

## 2. Live Win11 B70 Results vs `llama.cpp` Vulkan+MTP

| Metric (`gemma-4-26B-A4B-it-UD-Q8_K_XL`, Q8 KV, bare `PATH`) | Arcane Win11 B70 (P0-1+P0-2+P0-3) | `llama.cpp` Vulkan+MTP (ref) | Delta |
|---|---:|---:|---:|
| **`1×4K` 1-Slot Decode + MTP (`k=4` on circular SWA ring)** | **`102.15 tok/s`** (`[96.7, 102.15, 111.02]`) | `~85 tok/s` | **`+20.2%` Arcane** |
| **`1×4K` Wrapped-SWA `3,087`-tok Recall (`>3×` ring wrap + MTP)** | **`PASS`** (`global + local`) | — | Verified |
| **`1×4K + MTP` Peak B70 VRAM** | **`26.702 GiB`** | — | Fits with `>5 GiB` headroom |
| **`12×4K --draft` Burst Aggregate (`WCB ON`)** | **`293.32 tok/s`** (`12/12`) | `189.3 tok/s` | **`+55.0%` Arcane** |
| **`12×4K --draft` Burst TTFT p50 / max** | **`0.5264s / 0.528s`** (`1.22x`) | `0.88s / 0.89s` | **`-40.2%` Arcane** |
| **`12×4K --draft` Serial Slot-0 MTP (`temp=0.05`, same server)** | **`112.56 tok/s`** (`96` tok, TTFT `0.1117s`) | `~85 tok/s` | **`+32.4%` Arcane** |
| **`12×4K --draft` Quality Suite** | **`52/52`** | `52/52` | 100% PASS |
| **`12×4K --draft` FULL-4K Stress (`43,958` unique tok)** | **`30.173s`** (`1456.9 p-tok/s`, `12/12` recall, **`12/12` exact parity** vs HP-7 `WC`) | — | Verified |
| **`12×4K --draft` Peak B70 VRAM (incl. 461 MB MTP drafter)** | **`28.583 GiB`** | `~28.9 GiB` | **`-0.32 GiB` Arcane** |

## 3. Verification & Packaging

- **Win11 Portable Unit Tests:** `42/42 PASS`
- **WSL Full Serve + Planner + P0-3 Suite:** `584/584 PASS` (`14` skipped)
- **Drop-In Endpoints (`/slots`, `/tokenize`, `/apply-template`):** `3/3 PASS`
- **Portable `bmg_g31` ZIP:** `98911115` bytes, SHA-256 `e24b878d1366576a5625b77a669826ee82b3aaa53ced212308fa0074e101c80e` (`-VerifyBarePath` PASS, `0` orphan processes)
