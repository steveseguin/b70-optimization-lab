# Driver Stack & Historical Limits Audit (2026-12-06)

Hardware: 6× Intel Arc Pro B70 (`intel_gpu_bmg_g31`, 32 GiB VRAM/card), AMD EPYC 9015 (8C/16T), 15 GiB host RAM, Ubuntu 24.04 LTS.

## 1. Host Stack vs. Available Releases

| Layer | Installed on Host | Latest Available | Gap / Notes |
|---|---|---|---|
| **NEO (`libze-intel-gpu1`, `intel-opencl-icd`, `intel-ocloc`)** | `26.22.38646.7` (May 2026, frozen `intel-omix/0.3` APT repo) | `26.44.40734.8` (Nov 26, 2026, GitHub) | **22 weeks behind**; userspace unpacked at `/mnt/fast-ai/neo-26.44` (zero `sudo`) |
| **IGC (`libigc2` / `intel-igc-*-2`)** | `2.36.5` (May 2026) | `v2.43.9` (Nov 18, 2026, GitHub) | 7 minor releases; userspace unpacked in `/mnt/fast-ai/neo-26.44` |
| **GMMlib (`libigdgmm12`)** | `22.10.0` | `22.10.2` (bundled with NEO `26.44`) | Minor patch; userspace unpacked |
| **Level Zero Loader (`libze1`)** | `1.28.6` | `v1.36.0` (Nov 13, 2026, GitHub) | 8 minor releases; userspace unpacked |
| **oneAPI DPC++ / SYCL (`icpx` + UR)** | `2026.1.1-325` | `2026.2.1-990` (already in `oneAPI.list` APT) | 1 release behind (installable side-by-side) |
| **Linux Kernel (`xe.ko`)** | `7.0.0-38-generic` | `7.0.0-44-generic` (Ubuntu HWE APT) | 6 point builds |
| **GPU Firmware (`linux-firmware`)** | `...ubuntu2.29` | `...ubuntu3.1` (Ubuntu APT) | Minor update |
| **PCIe ASPM / Idle Clocks** | `pcie_aspm=[default]`, `min_freq=400 MHz` (`rp0=2800 MHz`) | `aspm=performance`, `min_freq=2800 MHz` | Runtime sysfs tuning only |

Why host APT never upgraded NEO: `/etc/apt/sources.list.d/intel-gpu-noble.list` is pinned to the frozen `noble/intel-omix/0.3` snapshot (`26.22.38646.7`).

---

## 2. Re-Audit of Historical Arcane Driver Workarounds on `NEO 26.44.40734.8 + L0 1.36.0`

All 4 historical workarounds built for `NEO 26.22` (`driverVersion = 0x010396f6`, build `38646`) were re-tested directly on `NEO 26.44.40734.8 + L0 1.36.0` (`driverVersion = 0x01039f1e`, build `40734`) via `/mnt/fast-ai/neo-26.44` (zero host changes):

| Historical Limit / Workaround | Host `NEO 26.22` (`38646`) | Userspace `NEO 26.44` (`40734`) + `L0 1.36.0` | Arcane Action Taken |
|---|---|---|---|
| **1. `zeMemPutIpcHandle` FD-reuse aliasing bug** (Wave-8K) | **FAILS** same-process re-init (`ok2=0`, stale FD-keyed IPC cache) | **FIXED** (`ok2=1`, consecutive 50-step TP=2 soaks `EXACT`) | Keep Wave-8K defensive lifetime + `<0.1 ms` hardware bitmask self-test so both `26.22` and `26.44+` stay 100% safe. |
| **2. Shared multi-GPU `sycl::context` 1:1 host-RAM mirroring** (`notes/2026-11-09`) | **BUG PRESENT** (`+512 MiB` `GPUActive` host RAM for 512 MiB VRAM) | **FIXED** (`+0 MiB` host RAM delta!) | Keep per-card contexts + IPC P2P for backward compatibility with host `26.22` (zero perf penalty vs shared context). |
| **3. Level Zero v2 Adapter (`SYCL_UR_USE_LEVEL_ZERO_V2=1`)** | Unverified / unstable on legacy `26.22` + `L0 1.28.6` | **ROCK SOLID & MASSIVE WIN** (100% bit-exact hashes: `1×` `+6.3%`, `4×` `+30.3%`, P56 `-22.8%` to `-36.9%`) | Default enabled in `scripts/run_neo2644.sh` (`SYCL_UR_USE_LEVEL_ZERO_V2=1`, `UR_L0_V2_FORCE_DISABLE_COPY_OFFLOAD=1`). |
| **4. Multi-GPU ESIMD `WG <= 8` IOH lock cap** (`xebit4_multi_gpu_flag`) | Required on `26.22` to avoid `pthread_rwlock_wrlock` barrier skew | **FIXED** — lifting cap unlocks Wave-8G `M=6..8` grouped MoE & `WG=16/32` ESIMD on TP=2/4 (`+17.1%` on `4×` lossless!) | **Auto-detected in Wave-8M:** `l0_driver_at_least_neo_26_44()` (`shared/device.hpp`) auto-lifts the cap when all selected TP devices are `>= 26.44.40734.8`, while honoring explicit `B70_MULTI_GPU_WG_CAP=0|1` (set `=1` to force legacy `26.22` reduction order). |

### Userspace `ocloc-26.44.1` + `IGC 2.43.9` AOT Check
- `/mnt/fast-ai/neo-26.44/bin/ocloc` (`-> root/usr/bin/ocloc-26.44.1`) with `LD_LIBRARY_PATH` pointing to `libigc.so.2.43.9` successfully AOT-compiled `intel_gpu_bmg_g31` kernels (`xe2_fa2_esimd.hpp`, 8 kernels) with **`0 B` spill/private/scratch** across all 8 kernels.
- `scripts/run_neo2644.sh` supports `B70_NEO_USE_OCLOC=1` to opt into userspace `ocloc-26.44.1` for A/B compiler testing without modifying `/usr/bin/ocloc`.

---

## 3. Verified Wave-8L Parity & Throughput Gains (`Host 26.22` vs `NEO 26.44 + L0 1.36 + v2 + Auto WG Cap Lift`)

All lossless runs produced **100% bit-exact identical output hashes** (`Host 26.22 == NEO 26.44 + v2`, `MTP=0 == DFlash-2`, `Host AR == P2P`, `ZERO_NEW_GPU_FAULTS`):

| Lane (`Qwen4-35B-A3B` + DFlash-2) | Host `26.22` (`L0 v1`) | Userspace `NEO 26.44 + L0 1.36 + v2` | Delta |
|---|---|---|---|
| `4× XeBit4 lossless` (P2P, avg of code/maths/prose) | `363.8 tok/s` | **`425.9 tok/s`** (`488.5` / `497.8` / `291.4`) | **`+17.1%`** |
| `4× XeBit4 speed` (P2P, avg) | `383.5 tok/s` | **`406.4 tok/s`** (`maths 494.9`, `prose 305.9`) | **`+6.0%`** |
| `2× XeBit4 lossless` (P2P, avg) | `317.4 tok/s` | **`352.6 tok/s`** (`maths 435.1`) | **`+11.1%`** |
| `1× XeBit4 speed` (avg) | `300.3 tok/s` | **`316.3 tok/s`** | **`+5.3%`** |
| `1× GGUF UD-Q4_K_XL lossless` (avg) | `194.9 tok/s` | **`200.9 tok/s`** | **`+3.1%`** |
| `4× Full BF16 OBLITERATED speed` (P2P, avg) | `303.6 tok/s` | **`319.3 tok/s`** (`code 390.7`) | **`+5.2%`** |

---

## 4. Usage & Recommendations

1. **Immediate (Zero-Risk, Zero-Sudo — Active Today):**
   Run Arcane via `experiments/own-xpu-runtime/b70-engine/scripts/run_neo2644.sh`:
   ```bash
   experiments/own-xpu-runtime/b70-engine/scripts/run_neo2644.sh \
       --model /mnt/fast-ai/llm-models/Qwen4-35B-A3B-XeBit4 \
       --dflash /mnt/fast-ai/llm-models/Qwen4-35B-A3B-Dflash2 \
       --cards 0,1,2,3 --mode lossless
   ```
   With Wave-8M's `l0_driver_at_least_neo_26_44()`, Arcane automatically detects NEO `>= 26.44.40734.8` across all selected TP devices and lifts the legacy `26.22` `WG <= 8` cap with no manual env flags needed.
2. **Optional Host-Level Follow-Ups (Only When Desired by Host Admin):**
   - **oneAPI `2026.2.1-990`**: Installable side-by-side via existing `oneAPI.list` APT repo (`/opt/intel/oneapi/2026.2`) without touching `2026.1`.
   - **Runtime sysfs power/clock lock**: Setting `pcie_aspm=performance` / locking GPU `min_freq` during benchmark sessions eliminates cold ramp latency from 400 MHz -> 2800 MHz.
   - **Host NEO `26.44` system upgrade**: Defer until userspace `run_neo2644.sh` has completed multi-hour soak across all lanes; zero urgency since userspace gets 100% of the runtime benefit today.

---

## 5. Wave-8P Follow-Up: `ocloc 26.44.40734.8 + IGC 2.43.9` Full AOT A/B (Verified!)

We built the exact same unified Wave-8O binary (`cc762fcdc8`) with host `ocloc 26.22 / IGC 2.36.5` vs userspace `ocloc 26.44.40734.8 / IGC 2.43.9` (`/mnt/fast-ai/neo-26.44`):
- **Binary size:** `342 MiB` -> **`326 MiB` (`-16 MiB`)**
- **`.ze_info` audit:** **`2,672 / 2,672` non-inkling Arcane kernels = `0` register spills**
- **Backward compatibility:** Verified `HOST_NEO2622_COMPAT_OK` (IGC 2.43.9 AOT binary runs cleanly on both host `NEO 26.22` and userspace `NEO 26.44`, `FAULTS_DELTA=0`).
- **Live A/B Results (same `NEO 26.44` runtime, identical bit-exact SHA-256 hashes across all 4 lanes):**

| Lane (Lossless DFlash-2, std3 256 tok) | IGC 2.36.5 | **IGC 2.43.9** | Delta | Hashes |
|---|---:|---:|---:|---|
| `1× XeBit4` | `261.91` (`311.3` code) | **`264.64`** (`315.6` code) | **`+1.0%`** | `100%` IDENTICAL |
| `1× GGUF UD-Q4_K_XL` | `213.42` (`245.2` maths) | **`217.57`** (`249.5` maths) | **`+1.9%`** | `100%` IDENTICAL |
| `1× GSQ-RCO-IQ3_S` | `150.21` (`167.9` code) | **`154.65`** (`172.9` code) | **`+3.0%`** | `100%` IDENTICAL |
| `4× XeBit4 P2P` (under load) | `392.03` | **`431.11`** (`498.7` code, `497.8` maths) | **Win** | `100%` IDENTICAL |

`scripts/build.sh` now auto-detects `/mnt/fast-ai/neo-26.44/bin/ocloc` (`IGC 2.43.9`) by default (`B70_USE_NEO2644_OCLOC=0` to opt out).
