# Wave-P2D — Bare-Metal Zero-Dependency Silero VAD v6.3 + Kokoro-82M TTS + `arcane_voice.cpp`

- **Date:** 2026-12-29 (UTC)
- **Base commit:** `fd8bd6bfb3` (Wave-P2C)
- **models:** `opus=impl kimi=r1-fix astra=r1+r2-xhigh-audit(PASS) carbon=scout+r1+r2-audit(PASS)`
- **playbook:** `no-change(CPU-only zero-dep Silero VAD v6.3 + Kokoro-82M TTS + CLI; no GPU kernel or hardware-ceiling changes)`

## Summary
Delivered a clean-room, **zero-third-party-dependency** C++20 voice binary (`arcane-voice`) implementing **Silero VAD v6.3** (`15/15` pure `F32` tensors), **Kokoro-82M TTS** (`546/548` pure `F32` tensors, `89` weight-norm pairs fused at load, exact `erff` GELU in ALBERT, upstream `SineGen._f02sine` phase interpolation, `0.003f` voiced noise), clean ARPAbet affricate/diphthong boundary preservation in `g2p_en.hpp`, and portable runtime AVX2+FMA+F16C dispatch (`ldd` stdlib-only, zero `mmap`, zero AVX-512 `ZMM=0`).

## Audit Closure (R1 → R2)
- **R1:** Carbon Pro (`P0=0 P1=1 P2=10 FAIL`) + Codex Astra 6.3 `xhigh` (`P0=0 P1=3 P2=11 FAIL`)
  - Caught **P1 #1:** voiced excitation `kNoise = 0.1f → 0.003f` (`33.3×` too loud).
  - Caught **P1 #2:** harmonic phase at audio rate → upstream `SineGen._f02sine` F0-rate unwrapped `double` cumsum (`rad_low * 300`, `rand_ini` at frame 0 for `h >= 1`, `align_corners=False` linear interp; constant `100 Hz` `t=0` gives `sin(2π·1.25) = 1.000000`).
  - Caught **P1 #3:** staged `silero_vad_16k.safetensors` Git blob `060928077315b47a43d9793aafc5f31b31a46a33` matches official **Silero VAD v6.3** (agreeing with our C++ graph), not v5 — relabeled & pinned honestly in `LICENSES.md`, `vad_silero.hpp`, `arcane_voice.cpp`, and tests.
  - Folded **all clean P2s** including `g2p_en.hpp` `CH→ʧ`, `JH→ʤ`, `OY→Y` root-cause fix (`nutshell`/`sweatshirt`/`boing` vs `church`/`drawing`), copy-and-swap, `F32` dtype & finiteness guards, `std::hypot`, `Act::snake` zero guard, `erff` GELU, `ConvTranspose`/`repeat_columns` bounds, `synthesize_ids(0)` rejection, `--verify` exact allowlist, `--opt=value` & flag-looking value rejection, EOF clamp, and portable default `CMakeLists.txt`.
- **R2 Final Sign-Off:**
  - **Carbon Pro R2 (`387542a9`):** `P0=0 P1=0 P2=0` — **`VERDICT: PASS`**
  - **Codex Astra 6.3 `xhigh` R2 (`task-23624`):** `P0=0 P1=0 P2=6` — **`VERDICT: PASS`** (6 non-blocking P2 nits noted: `weight_norm` `double` multiply, optional `ARCANE_VOICE_NATIVE_AVX2` flag, `%.2f` timestamp rounding, test tautology/coverage depth, CTest CLI registration).

## Verification
- **Live CLI (`af_heart`, `"Hello world, this is Arcane Voice running completely bare metal."`):**
  - Portable CMake Release (no `-mavx2`!): **`229.0 ms` for `4.550 s` (`RTF 0.0503`, `19.9×` RT)** (`bert 21.9`, `prosody 23.2`, `decoder 18.7`, `generator 189.3 ms` on `253.3 ms` CLI run).
  - WAV: `24 kHz`, `109,200` samples (`218,444 B`), SHA-256 `57e3dc346d904f4411712c6cac7a5fc4ed4b4f3b940a7758243c0a42265d2218`, **`peak 0.3973`, `rms 0.0466`, `non-finite 0`, bit-identical repeat**.
  - **Silero VAD v6.3:** silence max `0.0390`, 300 Hz tone max `0.7490`, Kokoro WAV `2` segments (`0.35–1.09 s`, `1.38–4.10 s`), **`mean 0.7671, max 1.0000`**.
  - Negative CLI: `--text --verify` → exit `2`, `--voice --tts` → exit `2`, `--text=--verify` → exit `0`.
- **4-Matrix Tests (`ARCANE_VOICE_REQUIRE_WEIGHTS=1`, `0` skipped):**
  - `test_voice_foundation_cpu`: **`41/41`** across AVX2 (`89,083`), Scalar (`89,066`), Portable (`89,083`), ASan+UBSan+LSan (`89,083`).
  - `test_voice_p2d_cpu`: **`27/27`** across AVX2 (`229,648`), Scalar (`229,640`), Portable (`229,648`), ASan+UBSan+LSan (`229,648`).
  - CMake `ctest`: **`2/2 PASS` (`2.77 s`)**.
- **Hygiene:** `ldd` stdlib-only (`libstdc++`, `libm`, `libgcc_s`, `libc`), `objdump %zmm == 0`, `env-check --strict-allowlist` `ok: true (65/22/7/0/0)`.
