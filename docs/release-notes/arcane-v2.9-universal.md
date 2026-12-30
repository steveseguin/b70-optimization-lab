# Arcane v2.9-universal — release notes

`models: opus=W73D2 kimi=W74 astra=W74 carbon=W74`

Arcane is the lab's unified zero-oneAPI inference runtime for Intel Xe2 (Arc Pro B70). **`v2.9-universal`** packages a freshly rebuilt unified engine (`bin/arcane`), native video tools (`bin/arcane_ltx25`, `bin/arcane_minimax_h3`), native tokenizer sidecar (`bin/arcane_tokenizer`), and complete stdlib server modules (`serve/universal_server.py`, `residency.py`, `host_ram.py`, `ws_stdlib.py`, `realtime_bridge.py`) from annotated tag **`arcane-v2.9-universal`** (`422d300be967addb91ef713e17606fe485033f43`).

## Highlights

### 1. Multi-Tenant Studio Serving, Host-RAM Integrity & Bundled Server Modules
- **Muse Glimmer 1.5 Wide & Multi-Chat (`Wave-P0`..`Wave-P1B`, `Wave-P2A`):** Out-of-band `X` interrupt and live-VRAM `KP` retention; `S=4` cliff fix (`+14%`), `S=16` parity, burst-LCP `WR` prefix reuse + `WS` per-slot sampling (`0-ULP`), and batched single-launch `fork_slot_kv` + `WC`/`WN`/`FK` (`0.41 ms` warm, `8/8` `0-ULP` parity, `257.45 agg tok/s`).
- **Live Translation & Voice/Realtime Bridge (`Wave-P1C`, `Wave-P2C`, `Wave-P3A`, `Wave-P3B`):** `ModelRegistry` residency + `MemAvailable` governor + PNA/CORS/auth + dual-LLM co-residency; `/v1/translate/live` 8-language SSE fan-out (`4.92×` TTFT, `8/8` parity); pure-stdlib RFC 6455 WebSocket + OpenAI `/v1/realtime` bridge and audio proxy with hardened cancel/shutdown lifecycle.
- **Host-RAM Integrity & Generalized `other_models` `WR`/`PARK` (`Wave-H1A`, `Wave-H1B`):** Non-ECC `XXH64` host-RAM checksums (`64.9 GB/s`, `0-ULP` exact) + unified `MemAvailable` budget; generalized `other_models_tu.o` `WR` warm restore (`5.80 ms` `RI=1` / `2.09 ms` `RI=0`) and `DenseGraph` anonymous-RAM `PARK`/`UNPARK` (`742–757 ms` vs `2.07 s` cold, `0-ULP` exact).
- **Bundle fix (`make-release.sh`):** Release tarballs now bundle `serve/host_ram.py`, `serve/residency.py`, `serve/ws_stdlib.py`, and `serve/realtime_bridge.py` alongside `serve/universal_server.py`, with dependency-pair checks (`residency.py` → `host_ram.py`, `realtime_bridge.py` → `ws_stdlib.py`), manifest hashes, `py_compile`, and clean `env -i` import verification.

### 2. NemoChonk `95B-A7B` & Cross-Platform Progress
- **NemoChonk `UD-Q4_K_XL` (`Wave-NC8`, `Wave-IKC1B`):** Double-buffered H2D pipelining (`B70_NEMOCHONK_H2D_PIPELINED=1` default, `135M`-schedule race-free, `0-ULP`), `HC_FUSE`/`HC_V2` attribution, and live `1×` B70 (`118 GiB` RAM) qualification (`68.94 tok/s`, `67.28 tok/s` mean, exact SHA, `TOTAL_NEW_GPU_FAULTS=0`).
- **Arcane Voice C++20 Foundation & Windows Xe-LPG (source in repo):** Bare-metal zero-dependency C++20 Silero VAD v6.3 + Kokoro-82M TTS + Whisper-tiny.en STT + POSIX/WinSock2 voice server (`Wave-P2B`/`D`/`E`/`F`), plus Windows Xe-LPG `Muse` narrow-tile fallback and qualification (`7c38df907a`). *(This release tarball targets Linux x86_64 BMG-G31.)*

### 3. Internal IKC Hardening & Bug/CI Fixes (`#761`, `#753`, `#768`)
- **Internal IKC Phase 0c–2D2 (`ikc-v0.9-internal`, `Wave-71`..`Wave-73E`):** Retired env/mutable kernel-header allowlists to `0/0` (`env-check --strict-allowlist 66/0/0/0/0`), completed live `24/24` device-timestamp capture and Phase 2 ledgers v2 (`11/12` + `11/12`), and froze the internal `ikc-v0.9-internal` baseline (`steve-b70s` continues Phase 3/4). *(Note: IKC remains strictly internal/pre-publication; no external `neural.download/ikc` or public `ikc.pyz` is published in this release.)*
- **`#761`:** Updated `test_dsv41_w22i_kquant_wg16_prefill_gpu.cpp` to forward `dsv41_plan()` into both `pf_wg16_env_enabled()` assertions and all 5 public launchers.
- **`#753`:** Synced `test_gemma4_w23e_e4b_swa_ring_242.cpp` fake `Graph` with `wide_slot_floor` + `slot_prefix_` and verified post-reset all-zero clearing across all 36 scenarios including throwing paths 3–5.
- **`#768`:** Fixed the `downloads.html` command builder benchmark lookup so enabling **Use local 1207 MTP weights** does not display a DFlash-2 speed as a 1207 MTP measurement.

## Download

| | |
| --- | --- |
| Tag | `arcane-v2.9-universal` (annotated tag -> exact commit `422d300be967addb91ef713e17606fe485033f43`) |
| Asset | [`arcane-v2.9-universal-bmg_g31-ubuntu2404-x86_64.tar.gz`](https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.9-universal/arcane-v2.9-universal-bmg_g31-ubuntu2404-x86_64.tar.gz) |
| Size | `96,070,232` bytes (`92 MiB`) |
| SHA-256 | `f35dd83ce9a90460a37bf7cb74609cf2d85235ebe665b84887813f8e5e37bf8c` |
| `manifest.json` SHA-256 | `cc616952e5c4311b2a04448f8940a9a2e0324f6aa16c2504a8655141b2f3522f` (`4,756` bytes) |
| `SHA256SUMS.txt` SHA-256 | `c5864498ea2694393f53ca1a9711ceb53ae949e252ca5e56ba58bda00a72c15c` (`201` bytes) |
| `bin/arcane` SHA-256 | `524c2e499798b5373b1a20f8983e587e287488e3303fe409f3e81ebda423676c` (`294,304,880` bytes, `71` images, `6,423` kernels, `6/19/31`, `new_or_changed=[]`) |
| `bin/arcane_ltx25` SHA-256 | `377732db751e1ea1c8bbb8e7ea9972d7cc81c30cbb1949d7bf45ff40b6a917b5` (`2,841,704` bytes, `59/59` `0/0/0`) |
| `bin/arcane_minimax_h3` SHA-256 | `1e47deed8fed39b8e6605c68122f5b9dbadd2d00d6943a6de6b7652e1a8fb9a7` (`2,961,928` bytes, `56/56` `0/0/0`) |
| `bin/arcane_tokenizer` SHA-256 | `e3fac7e64aa716104879c24123fc1a67f76cfcfdbd95ee268163d0fffec3d99d` (`375,440` bytes) |
| `serve/universal_server.py` SHA-256 | `ce280c2567fd8bafadba17efa34958710903d4d8d16fe84805957e02cc763eeb` (`740,022` bytes) |
| `serve/host_ram.py` SHA-256 | `4455c494dbd81471f8b2b9f0d8d058abc9afd2f86405d8386dc9352bc37eaff3` (`13,174` bytes) |
| `serve/residency.py` SHA-256 | `6b786287339eb26790dd5a3d49a5571d83ffa41d32db7423818d300f00fcf7ef` (`65,825` bytes) |
| `serve/ws_stdlib.py` SHA-256 | `816b533305becd64bdcbffaee0c0a6a026aba43d2c77dfe266f1331dda30e598` (`32,051` bytes) |
| `serve/realtime_bridge.py` SHA-256 | `29f1f9e542ccf3965508e38be5a6933b34798c781569e4076e181ec9ae8bd52b` (`61,504` bytes) |
| Release page / checksums / manifest | [Tag page](https://github.com/steveseguin/b70-optimization-lab/releases/tag/arcane-v2.9-universal) · [SHA256SUMS.txt](https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.9-universal/SHA256SUMS.txt) · [manifest.json](https://github.com/steveseguin/b70-optimization-lab/releases/download/arcane-v2.9-universal/manifest.json) |
| Machine-readable receipts | [`arcane-v2.9-universal-release-receipts.json`](arcane-v2.9-universal-release-receipts.json) |

## Verification

- `ARCANE_CHECK_TAG=arcane-v2.9-universal` — `refs/tags/arcane-v2.9-universal^{commit} == 422d300be967addb91ef713e17606fe485033f43` (verified locally and via GitHub API; video sources present on tag).
- `sha256sum -c SHA256SUMS.txt` — OK (outer dist and unpacked inner tree).
- Clean `env -i` zero-oneAPI `bash scripts/smoke-test.sh` — `Arcane smoke-test PASSED cleanly! Zero-oneAPI Arcane verification PASSED cleanly!`
- Clean `env -i` zero-oneAPI `serve/` imports (`universal_server`, `residency`, `host_ram`, `ws_stdlib`, `realtime_bridge`) — `SERVE_IMPORTS_OK`.
- Clean `env -i` zero-oneAPI `bin/arcane` live generation smokes on Card 4 (`0000:a3:00.0`, Lossless, `kv=f16`, `temp=0`, `gen=16`):
  - `LFM2.5-24B-A2B-Q8_0.gguf` — **`157.79 tok/s`**, `VRAM=23.80 GiB` *(license: `lfm1.0`, personal research/eval only)*.
  - `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` — **`37.07 tok/s`**, `VRAM=14.32 GiB`.
  - `PRE_FAULTS=0 POST_FAULTS=0 DIFF=0` (`TOTAL_NEW_GPU_FAULTS=0`).
- `arcane_zeinfo.py --baseline` on `bin/arcane` — `images=71 (+0), kernels=6423 (+0), spills=6 (+0), priv=19 (+0), tb=31 (+0), new_or_changed=[]`.
- `arcane_zeinfo.py` on `bin/arcane_ltx25` (`59/59 0/0/0`) and `bin/arcane_minimax_h3` (`56/56 0/0/0`).
- Host & audit gates: `test_dsv41_w22i_kquant_wg16_prefill_gpu` (`64/0` for unset, `=0`, `=1`), `test_gemma4_w23e_e4b_swa_ring_242` (`RESET cases=36 PASS`, `HOST PASS`, `test_source_wiring OK`), `test_make_release_packs_613` + `test_windows_portability_cpu` + `test_w50_b50_b60_planner` (`36/36 OK`), Codex Astra 6.3 read-only audit (`0/0/1`, dependency-pair P2 folded).
