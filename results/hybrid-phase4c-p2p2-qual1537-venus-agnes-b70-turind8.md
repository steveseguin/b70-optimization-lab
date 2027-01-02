# Hybrid Phase 4C — `arcane_p2p_bridge.py` Phase 2, Commit `1537421400` Live Qual, & `Agent-Venus-35BA3B` / `Agnes-3.1-Flash` on `1× B70`

- **Dispatch:** `ctTY3JkvvjECgRfk` | **Base commit:** `c16aec877fd3df1d2e94e71b94bbfcbc3b09928b` | **Qual target:** `1537421400`
- **Host / GPU:** `steve-TURIND8-2L2T` / `Intel(R) Arc(TM) Pro B70 Graphics` (`32,530,182,144` B OpenCL 3.0 NEO, `34,242,297,856` B Level-Zero, `0000:03:00.0`)
- **Secondary GPU (staged):** `NVIDIA TITAN RTX` (`24 GiB`, `0000:e1:00.0`, `nvidia-dkms-580` `580.196.11` staged in `initrd` for next reboot; no reboot performed)
- **models:** `opus=paused kimi=phase4c astra=phase4c carbon=phase4c`
- **Safety / Hygiene:** `journalctl_xe_fault_delta: 0`, `dmesg_fault_delta: null`, `temp_ggufs_deleted: true`, zero local path leaks
- **Dual Audits (v12 final):** Carbon Pro **`VERDICT: PASS — 0 P0, 0 P1`** (3 P2) | Codex `gpt-6.3-astra` **`VERDICT: PASS — 0 P0, 0 P1`** (1 P2)

## Track 4C-1 — `tools/arcane_p2p_bridge.py` Phase 2

- **Implemented:** `arcane-cap-v1` capability schema with canonical peer conflict rejection & fresh Tier-2 gate, 2-lane TCP framing (`arcane-ctrl` JSON + `arcane-bin` 32B header with CRC32C & strict contiguous `seq`), prefix-sticky HRW routing (BLAKE2b, idle-first, SHA-256 prefix key), zero-retry-after-first-token `FirstTokenLatch` with locked frame validation, atomic `ChunkReassembler` rejection/purge tracking, direct envelope wrapper-alias preservation, non-retryable send-timeout `ERR_DEADLINE`, and non-suppressible `PRIVACY_WARNING` / `RELAY_WARNING` with fail-closed `--accept-tier2-privacy-warning`.
- **Tests:** `tests.test_arcane_p2p_bridge` **`78/78 OK × 3` consecutive runs** (`11.092s`, `11.097s`, `11.098s`, `RC=0`).
- **Dual Audit Progression (`v9 → v12`):**
  - v9 closed `ChunkReassembler` reject/purge accounting and non-string `kind` preservation (`v10`: Carbon Pro `PASS`, Astra found 2 pre-existing P1s).
  - v10→v11 closed `iter_envelope_items` direct-envelope wrapper-alias handling, moved `_valid_frame` inside `self._pending_lock`, moved `ChunkReassembler.add` JSON decode + `reject_count` inside `self._lock`, and isolated `max_bytes_c2` / `BoolVRetryable502Transport` (`v11`: Carbon Pro `PASS`, Astra found 1 pre-existing P1).
  - v11→v12 classified `SubprocessNinjaP2PTransport._run` `TimeoutExpired` and raw `(TimeoutError, subprocess.TimeoutExpired)` send failures as non-retryable latched `504 ERR_DEADLINE` while preserving retryable `ERR_TRANSPORT` for pre-dispatch `OSError`, plus explicit `pr.retry_vetoed = True` on `_from_chunk and not done`.
  - **Final v12:** Carbon Pro **`VERDICT: PASS — 0 P0, 0 P1`** | Codex Astra **`VERDICT: PASS — 0 P0, 0 P1`**.
- **SHA-256:** `tools/arcane_p2p_bridge.py` `f37c790abb81f62875da707523be559fbf5dac0b6f79d87eec7af26c8bcc3fa2` | `tests/test_arcane_p2p_bridge.py` `c402989da0059ef68ddbbcfbb4a942570f8f0b84fa0d78ecfba0954b43a17e09`.

## Track 4C-2 — Zero-Compile Live `1× B70` Qualification (`1537421400`)

| Check | Result |
|---|---|
| `ikc_selftest` | `checks=89 fails=0 host_only=0 no_fma=0` (`RC=0`) |
| `ikc.pyz check --demo --sarif --badge` | `status=pass`, SARIF `2.1.0`, SVG `783 B`, badge `pass`, caught all 4 injected defects |
| Unit suites | `test_api_conformance_2027` `13/13 OK` (`7.66s`), `test_ikc_v2_sdk_and_sarif` `5/5 OK` (`2.771s`), `cli_test_b70_daemon_auth` `4/4 OK` (`0.074s`), `cli_test_ui_security_and_lora_cli` `11/11 OK` (`0.811s`) |
| Python encoder ban | `PY_ENCODER_BAN_CLEAN=1` |
| Live `1× B70` `universal_server.py` | `GET /health=200`, `GET /ui=200` (`17,481 B`, `0` external URLs), `4/4 tool_choice=200`, `17` images `400`, `SIGTERM rc=0`, `XE_DELTA=0` |

## Track 4C-3 — `Agent-Venus-35BA3B` & `Agnes-3.1-Flash` on `1× B70`

- **`Q2_0=42` full-tensor HF header scan:** `0` hits of `42` (`Q2_0`), `142` (`PQ2_0`), or `143` (`PTQ1_0`) across all `10` quants (`912/912` tensors for Venus, `1086/1086` for Agnes; all `arch=qwen4exp`).
- **Engine compatibility finding (`qwen4_graph.hpp:3149`):** `ffn_gate_exps` and `ffn_up_exps` must share quant type/shape. Bartowski mixed-quant `Agent-Venus-35BA3B-IQ2_S.gguf` (`a7e9d4b6...`) failed at load (`RC=1`, `1.402s`: `Mismatched ffn_gate_exps / ffn_up_exps type or shape on layer 0`), whereas uniform `IQ2_XS` and all 5 `Agnes-3.1-Flash` quants have `mism_layers=0`.

| Model (`mode=lossless`, `kv=f16`, `mtp=2`, `ctx=2048`) | VRAM | Load | Prefill | Decode | MTP Accept | Output |
|---|---|---|---|---|---|---|
| `Agent-Venus-35BA3B-IQ2_XS.gguf` (`fc25b666...`) | `12.55 GiB` | `7.07s` | `223.0 tok/s` (`13` tok / `58.31 ms`) | **`110.64 tok/s`** (`9` tok / `72.31 ms`) | `4/8` (`50.0%`, `2.00` tok/step) | `"The capital of France is Paris."` |
| `Agnes-3.1-Flash-IQ2_S.gguf` (`5f954173...`) | `15.38 GiB` | `10.54s` | `319.9 tok/s` (`13` tok / `40.64 ms`) | **`150.97 tok/s`** (`32` tok / `205.34 ms`) | `19/24` (`79.2%`, `2.58` tok/step) | `"The capital of France is Paris. Paris is located in the north-central part..."` |

All temporary GGUFs deleted (`temp_ggufs_deleted: true`). Evidence SHA-256 manifest recorded in the companion JSON (`evidence_sha256`, using passing `cli_test_*.log` outputs).

## Deferred Non-Blocking P2s
Recorded in companion JSON (`track_4c1_p2p_phase2.deferred_p2s`): deterministic `read` gating in `test_v12`, CLI exit-code audit for `SubprocessNinjaP2PTransport._run`, `latch.latch()` symmetry on response-wait timeout, snapshotting `_ewma` under `_peers_lock` in `online_peer_summary`, `active_pool` membership check in `_send_conn`, and wrapper-dict `req_id` note in `iter_envelope_items`.
