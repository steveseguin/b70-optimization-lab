# Wave 8C: `arcane-v2.11-universal` Strict `env -i` Card-4 Release Smoke — **PASS**

- **Wave:** `turind8-wave8c-v211-universal-env-i-smoke`
- **Draft release:** `untagged-ae74e58f3b1caeb5dada` (target `5111ab3080`) | **Archive:** `arcane-v2.11-universal-bmg_g31-ubuntu2404-x86_64.tar.gz`
- **HEAD commit:** `d1f6aaec84839ada9ee30832963e5beb511f09e5` | **Host:** `steve-TURIND8-2L2T` (zero repo edits, zero compiles)
- **Verdict:** **PASS — ALL RELEASE GATES GREEN (`SHA256`, `env -i smoke-test.sh`, `0` oneAPI leaks, `9/9` imports, live Card-4 `MiniCPM-o-5_5-Q4_K_M` HTTP `200`, `SIGTERM 0.414 s rc=0`, `journal_fault_delta=0`).**

## 1. Exact SHA-256 Verification

| Asset | Expected / Verified SHA-256 | Status |
|---|---|---|
| `arcane-v2.11-universal-bmg_g31-ubuntu2404-x86_64.tar.gz` | `7a09d6b5e88dbb10cfc49fed444bd4627202cfabdecadf26ee904a25e4e2f3b7` | **OK** |
| `manifest.json` | `cedc9af3ded94e8b8cbc2483e7c22978668e012d965b161ade2f578247b1ef41` | **OK** |
| `bin/arcane` | `621bfc1ca1f6ef404676b62a46d1151b387aaa978dee45d96bb137106b31deba` | **OK** |
| Release `SHA256SUMS.txt` | `2/2` files | **OK** |
| Internal `SHA256SUMS.txt` | `29/29` files | **OK** |

## 2. Strict `env -i` Offline Checks (Zero `/opt/intel/oneapi`, Zero `PYTHONPATH`)

- **`scripts/smoke-test.sh`:** **`PASS` (`rc=0`)** — `==> Arcane smoke-test PASSED cleanly!`
- **`ldd` / `RUNPATH` scan (`LD_LIBRARY_PATH=<pkg>/lib`):** **`0` `/opt/intel/oneapi` leaks**, **`0` `not found`** across `bin/arcane`, `bin/arcane_ltx25`, `bin/arcane_minimax_h3`, `bin/arcane_tokenizer`, and all `7` bundled `lib/*.so*`.
  - *Non-blocking polish note:* `bin/arcane` has no ELF `RUNPATH=$ORIGIN/../lib` (unlike `arcane_ltx25` and `arcane_minimax_h3`), so bare `ldd bin/arcane` without `LD_LIBRARY_PATH=<pkg>/lib` reports `libsycl.so.9 => not found`. Both `scripts/on-card.sh` and `scripts/smoke-test.sh` export `LD_LIBRARY_PATH=<pkg>/lib`.
- **`env -i python3 -I -B` `serve/*.py` imports:** **`9/9` PASS** (`audio_helper_server.py`, `host_ram.py`, `omni_vision_policy.py`, `realtime_bridge.py`, `residency.py`, `tts_helper_server.py`, `universal_server.py`, `vision_shm_ring.py`, `ws_stdlib.py`).

## 3. Live Card-4 `env -i` Inference (`MiniCPM-o-5_5-Q4_K_M.gguf`)

- **Clean env:** `env -i PATH=/usr/bin:/bin HOME=<tmp-home> ZE_AFFINITY_MASK=4 LD_LIBRARY_PATH=<pkg>/lib` (physical Card 4 `0000:a3:00.0` only; other cards untouched).
- **`/health`:** **`HTTP 200`** (`status="ready"`) in **`10.01 s`**, `mode=lossless`, `kv=f16`, `r4=20.136 GiB`.
- **`/v1/chat/completions`:** **`HTTP 200`** | `pt=27` | `ct=18` | `total=296.97 ms` | **`e2e=60.61 t/s`** | `finish_reason=stop`
  - Output: `"A GPU matrix-multiply engine performs massive parallel calculations to rapidly multiply large arrays of numbers."`
- **Shutdown:** `SIGTERM` **`0.414 s`**, **`rc=0`**, `forced_sigkill=False`, `orphans=0`.
- **Host memory:** `mem_before=6,203.6 MiB` | `mem_min=5,829.5 MiB` | `mem_after=6,149.4 MiB` | `swap_after=22,115.1 MiB`.
- *Note:* Initial smoke script polled `/health` expecting `status=='ok'` instead of `'ready'`; it loaded cleanly in `9.06 s` and exited `rc=0` on `SIGTERM` with `0` orphans and `journal_fault_delta=0`. Re-run after matching `status=='ready'` passed end-to-end.

## Hygiene

- `zero_repo_edits=true`, `zero_compiles=true`, local lab dirty files: `0`, `orphans_after_exit=0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
