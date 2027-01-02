# `[steve-b70s-qwen38-verify-and-bmg-g21-aot]` — Linux `intel_gpu_bmg_g21` AOT Cross-Compile & Packaging Readiness

- **Date (UTC):** 2026-12-31
- **Host:** `steve-b70s` (`4× Intel Arc Pro B70`, `115 GiB` RAM, `icpx 2026.3.0`, `ocloc 26.44.40734.11`, Level Zero `1.18.40734+11`).
- **Base Commit:** `39cbc67a05e2a2511ef67b64cb2a5474a187e057`
- **Models:** `opus=none(build-packaging) kimi=k3.2-flash(high,ro-audit) astra=none(build-packaging) carbon=paused(credit-directive)`
- **Hardware Note:** No physical `BMG-G21` GPU is installed on `steve-b70s`; this receipt verifies Linux `intel_gpu_bmg_g21` (Arc Pro B60/B50, Arc B580/B570) AOT cross-compilation, `.ze_info` + `ikc.pyz` kernel/GRF/spill parity vs `bmg_g31`, and zero-oneAPI release tarball packaging only.

## Part 1 — `Qwen3.8-27B` Bonus Check

- `Qwen3.8-27B*.gguf` is **not present** under the mounted models directory (only `Qwen3.5-9B-Q8_0.gguf` was found). Skipped cleanly per dispatch instructions.

## Part 2 — Linux `intel_gpu_bmg_g21` AOT Cross-Compile & Parity

- **Build command:** `B70_AOT_TARGET=intel_gpu_bmg_g21 B70_BUILD_LTX25=0 B70_BUILD_MINIMAX_H3=0 B70_COMPILE_JOBS=4 B70_LINK_JOBS=8` into an isolated build directory — **`rc=0`** on the first attempt (`299,743,504 B` `b70_engine`, `375,440 B` `arcane_tokenizer`).
- **ELF target verification:** `HAS_G21=True`, `HAS_G31=False`.
- **Dual-installed `bmg_g31` binaries untouched:** `9cc76f5643144dd5f1b516d367b5adcea5566e236e628a8588b549731b74bb0d`.
- **`bmg_g21` SHA-256:** `0b91951cceed67ccd1f683917a6a1a053937efb9076e7449dbda6abf74d0f00d`.

### `.ze_info` & `ikc.pyz scan --profile intel-xe` Comparison (`bmg_g31` vs `bmg_g21`)

| Metric | `bmg_g31` (`9cc76f56…`) | `bmg_g21` (`0b91951c…`) | Diff |
|---|---:|---:|:---:|
| AOT images | `76` | `76` | `0` |
| Embedded kernels | `6,590` | `6,590` | `0` |
| Spill kernels | `19` | `19` | `0` (`new_or_changed=[]`) |
| Private-mem kernels | `17` | `17` | `0` |
| Thread-buffer kernels | `42` | `42` | `0` |
| `ikc.pyz` `grf_count` (`128` / `256`) | `6,454` / `136` | `6,454` / `136` | `0` |
| `ikc.pyz` `simd_size` (`1` / `16` / `32`) | `2,831` / `3,565` / `194` | `2,831` / `3,565` / `194` | `0` |
| Exact field diffs across 6,590 kernels | — | — | **`0`** |

*(Fields compared: `grf_count`, `simd_size`, `spill_bytes`, `spill_fill_bytes`, `private_bytes`, `scratch_bytes`, `thread_buffer`, `status`. The `ikc.pyz` `violations=2850` total equals `2,831` ESIMD `simd_size=1` kernels + `19` known spills, identical to `bmg_g31`.)*

### Zero-OneAPI Release Tarball (`make-release.sh --gpu-target bmg_g21`)

- **Archive:** `arcane-v2.12-g21-readiness-bmg_g21-ubuntu2404-x86_64.tar.gz` (**`85M`**, SHA-256 `0514a664feb4c0c5f21ec4c41960ad57582ba82787afbf14b2c9b8474673a277`).
- **Manifest:** `manifest.json` (`gpu_target=intel_gpu_bmg_g21`, `gpu_label="Intel Arc BMG-G21 (Arc Pro B60/B50, Arc B580/B570)"`, SHA-256 `067675306224fbe9aabb7185732a302bdf01ea2bb8c8e4a58b04f429ea5ea1bc`).
- **Checks:** outer + unpacked `sha256sum -c SHA256SUMS.txt` **OK**, `env -i PATH=/usr/bin:/bin bin/arcane --help` **`rc=0`**, `ldd -r` **`ZERO_ONEAPI_LEAKS=1` (`LEAK_COUNT=0`)**, `smoke-test.sh` **PASSED**.
- **Minor packaging note:** passing `--tokhelper` explicitly bundled both `bin/arcane_tokenizer` and an identical copy at `bin/tokhelper` (`375,440 B`); omit `--tokhelper` for canonical `bmg_g21` releases.

### Build Script Fix

- [`arcane/scripts/build.sh`](../arcane/scripts/build.sh) (lines `76–80`): resolve relative `OUT` paths against `$PWD` before subshells `cd` into `$HERE`, fixing the `arcane_ltx25.src_sha256` / `arcane_minimax_h3.src_sha256` failure when `OUT` is relative (e.g., `arcane/build/b70_engine`).

## Hygiene

- Pruned `663M` build dir + `85M` dist dir + extracted dir; **`66 GiB` free** on `/` (well above `25 GiB` floor).
- `dmesg` fault/hang/reset/page-fault count: `2 → 2` (`TOTAL_NEW_GPU_FAULTS=0`).
