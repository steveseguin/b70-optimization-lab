# Wave-P2B — Zero-Dependency Clean-Room C++20 Arcane Voice Foundation

- **Date (UTC):** 2026-12-29
- **Base commit:** `7782fd5cee`
- **models:** `opus=none(track-a-p2a) kimi=impl+r1-fix astra=partial-audit-xhigh(flagged-istft-overflow;false-positive-filter) carbon=r1+r2-audit(PASS)`
- **playbook:** `no-change(CPU-only zero-dep audio/DSP/safetensors/G2P foundation; no GPU kernel or hardware-ceiling changes)`

## Scope (7 new files, strictly inside `arcane/voice/`)
- `arcane/voice/audio_io.hpp` — RIFF/WAVE reader/writer (PCM16, PCM24, IEEE F32, strict 16-byte `WAVE_FORMAT_EXTENSIBLE` GUID + `cbSize` + `wValidBitsPerSample` validation, duplicate `fmt `/`data` rejection, non-finite sample sanitization), lock-free SPSC `RingBuffer`, `KaiserResampler`.
- `arcane/voice/simd_avx2.hpp` — Runtime-dispatched AVX2+FMA+F16C kernels (with exact scalar fallbacks, zero AVX-512): `f16`/`f32` conversions (`_MM_FROUND_NO_EXC`), `exp256_ps` (NaN/`±Inf` parity), `sin256_ps`, `silu`/`gelu`/`snake`, `double`-accumulated `layernorm`/`groupnorm`, `conv1d`, `double`-twiddle `fft_inplace`, zero-shift `stft`/`istft` (`win_length < n_fft`, overflow-checked `size_t` spans), `mel_filterbank`, `log_mel_spectrogram`.
- `arcane/voice/tensor_ops.hpp` — C-compatible ABI vtable (`abi_version`, `struct_size`, optional `groupnorm`/`destroy` hooks, null-pointer checks) ready for future SYCL Xe2/Xe1 backend drop-in.
- `arcane/voice/weights.hpp` — Zero-`mmap` POSIX `pread` + hardened minimal JSON safetensors reader (`kMaxHeader=32 MiB`, `S_ISREG`, UTF-16 surrogate & duplicate-key checks, strict numbers, sorted overlap rejection, zero-element tensor safe reads).
- `arcane/voice/vad_silero.hpp` — Stage-1 zero-weight real-time `EnergyVad` (20 ms frames, 200 ms pre-roll, onset/hangover, `pre_roll_frames == 0` / `< onset_frames` rejected, non-finite `noise_floor_db_` immunity) + honest `SileroV5Runner` Stage-2 hook (`ready() == false`).
- `arcane/voice/g2p_en.hpp` — Clean-room permissive English normalizer + G2P (zero GPLv3 `espeak-ng`, zero `spaCy`): nested/unclosed/orphan `<think>` filtering + zero-width char stripping, overflow-safe currency/negative/big-integer expansion (`quadrillion`/`quintillion` + digit fallback), CMUdict bad-phone entry rejection, 2-letter CV `lts_arpabet` preservation, TSV custom dict with inline `#` comments & escapes.
- `arcane/voice/tests/test_voice_foundation_cpu.cpp` — 41 standalone gtest-free C++20 CPU tests.

## Audits
- **Carbon Pro R1 (`568517ab`):** `P0=2 P1=8 P2=11` `VERDICT: FAIL` → all 21 findings fixed by Kimi K3.2 Flash (`task-23100`).
- **Carbon Pro R2 (`6276d736`):** `P0=0 P1=0 P2=10` `VERDICT: PASS` (zero third-party deps, zero `mmap`, zero AVX-512, zero `std::stoull`).
- **Codex Astra 6.3 `xhigh` (`task-23207`):** Exited `1` on a false-positive OpenAI cybersecurity content filter while scanning parsers, after flagging unchecked `size_t` math in `istft` (`simd_avx2.hpp:876-882`).
- **Post-R2 hardening folded:** `simd_avx2.hpp:856` (`padded.size() - hop_length` underflow), `simd_avx2.hpp:876-890` (`istft` `size_t` overflow guards), `audio_io.hpp:128` (`18u + cb_size <= sz`).

## Verification (run after final edit)
| Build | Result | Assertions |
|---|---|---:|
| AVX2 (`-mavx2 -mfma -mf16c -Wall -Wextra -Werror`) | `41 passed, 0 failed` | `89,083` |
| Scalar (`-DARCANE_VOICE_NO_AVX2=1`) | `41 passed, 0 failed` | `89,066` |
| ASan + UBSan (`-fsanitize=address,undefined`) | `41 passed, 0 failed` | `89,083` |
| Portable (no `-mavx2`) | `41 passed, 0 failed` | `89,083` |

- `ldd /tmp/wave_p2/test_voice_avx2`: stdlib only (`libstdc++`, `libm`, `libgcc_s`, `libc`).
- `objdump -d /tmp/wave_p2/test_voice_avx2 | grep -c '%zmm'`: **`0`**.
- Zero GPU rebuild; zero edits outside `arcane/voice/`.
