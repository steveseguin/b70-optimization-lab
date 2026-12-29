# Wave-IKC1B — Live NemoChonk (`95B-A7B`) `steve-b70s` Qualification, Offline ROCm/CUDA Profiles & Typed L0 Handles

- **Date:** 2026-12-29 (UTC)
- **Host:** `steve-b70s` (`1× Intel Arc Pro B70`, `0000:43:00.0`, BMG-G31, `32 GiB`, `icpx 2026.3.0`, NEO `26.44.40734.11`)
- **Base / Frozen IKC Core baseline:** `2afd494a60` (zero edits to `tools/ikc/*.py`, `arcane/include/kernels/**`, `build_phase2_ledgers.py`, or `results/ikc-ledgers-*`)
- **Binary SHA-256:** `6719ccf7091cb09bee647c57fd73a1293859fad7dc5412d5c1e86709755161f2`
- **models:** `opus=typed-l0-handles kimi=rocm+cuda-offline-profiles+1pass-fix astra=none(queued-ikc1c) carbon=trackC-pass(0/0/2)+trackB-r1-caught6p1`
- **playbook:** `no-change(qualification receipt, typed L0 handle migration, and offline ROCm/CUDA static profile parsers; zero GPU kernel changes)`

## Track A — Live NemoChonk (`95B-A7B`, `PREWARM=ram`, `ram_integrity=1`)

Preflight: `offline_blocks=[53, 54, 56, 57]` (`8,192 MiB`), `memory55=online` (`packet58.md` contract: `54/56` mandatory), `edac_mc_count=0`, `cmdline_persist=false`, `MemAvailable=109,618 MiB`.
Flags: `--ctx 4096 --spec 3 --kv f16 --mode lossless --prompt "The capital of France is"`, `B70_NEMOCHONK_PREWARM=ram B70_NEMOCHONK_STAGE_MB=64 B70_NEMOCHONK_RAM_INTEGRITY=1 B70_NEMOCHONK_RAM_VERIFY_H2D=0`.

| Run | `B70_PROF` | `gen` | `load_s` | `hash / verify (ms)` | `decode tok/s` | Full-line SHA-256 | `ok` | `swap_d` (KiB) | New Faults |
| --- | ---: | ---: | ---: | ---: | ---: | --- | --- | ---: | ---: |
| `nc_clean_r1` *(parallel Kimi+Opus CPU load)* | `0` | `128` | `293.44` | `1123.9 / 972.3` | `65.62` | `46ccaa3797d7d17e…` | `True` | `+66,300` | `0` |
| `nc_clean_r2` | `0` | `128` | `318.67` | `698.0 / 695.1` | **`68.94`** | `46ccaa3797d7d17e…` | `True` | `+23,404` | `0` |
| `nc_prof_r1` *(device-span profile only)* | `1` | `64` | `258.08` | `716.1 / 713.7` | `42.49` | *(gen=64)* | `True` | `+3,348` | `0` |

- Clean mean (`B70_PROF=0`, 2 fresh processes): **`67.28 tok/s`** (`exact_match=true` vs expected `46ccaa3797d7d17ecd1cd49aaa3711ba3186fa8953e24fa203b8061757253e1f`), **`TOTAL_NEW_GPU_FAULTS = 0`**, `hit_rate=77.85%`, `pcie_h2d_MiB=15,229.9`, `evictions=0`, `overflow=0`.
- Device-span highlights (`nc_prof_r1`, separate from clean speed — remember `icpx 2026.3.0` `B70_PROF=1` adds `~16–17 µs/launch`): `wall=43.240 ms/step`, `gpu_busy=27.782 ms/step (64.4%)`, `idle_gaps=15.344 ms/step`, top gap `moe_down -> moe_pack_xetile16 = 13.364 ms/step`, `h2d_submit=24.563 ms/step`, `h2d_wait=19.203 ms/step`, `dense_q8_gemm=6.655 ms/step`, `moe_down=3.811 ms/step`, `gdp_prep_rec=3.031 ms/step`, `hc=2.849 ms/step`, `moe_up=2.617 ms/step`, `mtp_draft=2.035 ms/step`.
- *Honest note on `swap_delta_kib` (`+93,052 KiB` total across 3 processes):* minor page-out occurred during `PREWARM=ram` allocation under concurrent CPU worker activity (`nc_clean_r1` `+66.3 MiB`, `nc_clean_r2` `+23.4 MiB`, `nc_prof_r1` `+3.3 MiB`); `MemAvailable` remained `>= 104.9 GiB` throughout.

## Track B — Offline Static Profiles (`amd-rocm` & `nvidia-cuda`, Zero Core Edits)

- Added `tools/ikc/profiles/amd-rocm/{profile.json,__init__.py}` and `tools/ikc/profiles/nvidia-cuda/{profile.json,__init__.py}` (`status: "offline-static-only"`, `register_gates: false`, no `"default"` key, `# SPDX-License-Identifier: Apache-2.0`, pure stdlib).
- 10 synthetic fixtures under `arcane/tests/ikc_profiles/` (outside `tools/ikc/profiles/` so `ikc.pyz` stays `~35 KB << 5 MB`).
- Carbon Pro 1-round audit (`1d4dc6b8`) found **6 P1s** (BE vs LE MessagePack, `b"AMDGPU"` V3 note owner, YAML block merge/hex/dup-key, `ptxas` overwrite/mixed `cuobjdump`, `ptxas fatal :`, unanchored prose fake-zero / incomplete `cuobjdump` / `bytes lmem`). All 6 + clean P2s (`TemporaryDirectory` `ikc.pyz`, bool `exit_code`, `SHT_NOBITS` `.shstrtab`, truthful `spill_bytes`) were fixed in Kimi's 1-pass fix (`task-25793 EXIT=0`, per the 1 review + 1 fix pass cap).
- Verification: `test_ikc_offline_profiles` **`34/34 PASS`**, `test_ikc_multi_profile_default` **`6/6 PASS`**, `test_ikc_lints` **`12/12 PASS`**, `lint_core.py` **`0 errors`**, zero Core edits.

## Track C — Typed Level Zero Handles in `arcane_tier_b_v0.h`

- Migrated `arcane_tb_module_create` from `void* ze_context, void* ze_device` to `ze_context_handle_t context, ze_device_handle_t device` across 4 files (`+28/-25`, matching `docs/ikc-phase3-tierb-q8p-spec.md` §4.1; C binary ABI unchanged).
- Verification: `gcc -std=c99` PASS, `gcc -std=c11 -fshort-enums` PASS, swapped `(device, context)` compile-fail PASS (C99, C11, C++20), `test_tier_b_facade_cpu` **`36,384/0 PASS`** (ASan+UBSan), `test_ikc_phase0a_cpp_negatives` **`4,019/0 PASS`** (nosan + ASan+UBSan), `tier_b_g4_runner.cpp` syntax PASS.
- Carbon Pro audit (`e4c78a31`): **`P0=0, P1=0, P2=2, VERDICT: PASS`** (follow-up P2s: check in compile-fail script and update doc §4.1 note).
