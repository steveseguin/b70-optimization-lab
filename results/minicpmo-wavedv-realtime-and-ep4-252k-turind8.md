# Wave DV `/health` & Direct `/v1/realtime` Root-Cause + `4x B70 EP4` DeepSeek-V4.1 `252K` & `64K ABBA` (TurinD8)

- **Wave:** `b70-wavedv-direct-realtime-and-ep4-252k-turind8`
- **Host:** `steve-TURIND8-2L2T` (`6x Intel Arc Pro B70 32 GiB BMG-G31`, AMD EPYC 9015 8-core, `15 GiB` RAM)
- **Engine Disclosure:** Zero compile; HEAD `arcane/serve/universal_server.py` (`6b8d35f1`, includes Wave DV `39e2ce1091`) symlink-bundled with pinned pre-Wave-2/3 `b70_engine` (`sha256=19b0c3d90312...`). **No vision FPS or Wave-2/3 speed claims are mixed.**
- **Headline Result:** **Wave DV `/health` fix `5/5 PASS`** (`native_audio`, `native_tts`, `native_token2wav`, `native_omni=true`, `tts={enabled: false}`), **direct `/v1/realtime` `501` root cause pinned to `universal_server.py:14768-14769`**, **`4x B70 EP4` `252K` hit `69.08 tok/s` (`2.73x`, `88.4%` accept, `100%` bit-exact)**, and **`64K ABBA` cleanly resolved `fb0d578160` variance (`30.95 → 76.75 tok/s = 2.48x`, `4/4` bit-exact with `EP6 435f5c159e`)!**

## Part 1 — Card-4 Direct `universal_server.py` (`6b8d35f1`, Wave DV Verified)
- **Wave DV `/health` schema (`5/5 PASS`, `0` key collision):** `native_audio=MiniCPM-o-5_5-audio-F16.gguf`, `native_tts=MiniCPM-o-5_5-tts-F16.gguf`, `native_token2wav=token2wav-gguf`, `native_omni=True`, `tts={'enabled': False}`, `kv=f16`, `vision_max_slice_nums_default=9`.
- **Towers loaded on Card 4:** `vision=1,160 MiB`, `audio=687 MiB`, `tts=1,000 MiB`, `token2wav=1,060 MiB` (`23.86 GiB` total in `13.21 s`); `fdinfo` `r0=0.002, r1=0.002, r2=0.002, r3=0.002, r4=23.962, r5=0.002`; `same_engine_pids=True`; `resets=0→0`; `orphans=0`.
- **Direct `/v1/realtime` WebSocket smoking gun (`universal_server.py:14768-14769`):** Bypassing `b70d` and connecting directly to `universal_server.py` still returned **`HTTP/1.1 501 Not Implemented`** because `_ws_refused()` checks `if not voice_server: return refuse(501, 'voice_server_required', ...)` unconditionally even when `native_omni=true`. Enabling managed native omni `/v1/realtime` requires updating BOTH `_ws_refused()` and `cli/b70_cli/daemon.py` WS proxying.

## Part 2 — `4x B70 EP4` (`cards 0,1,2,3`, `r4/r5=0.002 GiB` Idle) DeepSeek-V4.1 `--kv fp4 + --spec 5` DSpark

### Occupied `252K` (`ctx=262144`, `320t`)
| Arm | PF (t/s) | Decode (t/s) | Speedup | DSpark Steps | Drafted / Accepted (%) | Tok/Step | Empty / Reject | Raw IDs Parity (`s5 == s0`) |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `ep4_252k_fp4_s0` | `1,903.26` | `25.33` | `1.00x` | — | — | — | — | `sha=e6c98515e321` |
| `ep4_252k_fp4_s5` | `1,955.92` | **`69.08`** | **`2.73x`** | `61` | `292 / 258 (88.4%)` | `5.23` | `0 / 0` | **`100%`** (`sha=e6c98515e321`) |

> `ep4_252k_fp4` extracted `class ShardAllocator` and all 4 `[ACTIVE]` constants (`6, 32, 4, 16`) with `0` decoys; hit `max_tokens=320` mid-method before reaching `assert`/`VERIFIED_CHECKSUM`.

### Clean Paired `64K` `ABBA` Re-Check (`ctx=65536`, `320t` — Resolves `fb0d578160` Variance)
| Arm | PF (t/s) | Decode (t/s) | `MemAvailable` ready (MiB) | `s5 == s0` / `EP6` Parity | Active Rubric |
|---|---:|---:|---:|---|---|
| `ep4_64k_abba_s0_a` | `1,945.31` | **`29.73`** | `5245.0` | `100%` (`sha=f577a63b8904`) | `PASS`, decoys=`0` |
| `ep4_64k_abba_s5_a` | `1,959.63` | **`74.71`** | `4704.1` | `100%` (`sha=f577a63b8904`) | `PASS`, decoys=`0` |
| `ep4_64k_abba_s5_b` | `1,972.19` | **`78.79`** | `5203.8` | `100%` (`sha=f577a63b8904`) | `PASS`, decoys=`0` |
| `ep4_64k_abba_s0_b` | `1,981.60` | **`32.17`** | `4818.1` | `100%` (`sha=f577a63b8904`) | `PASS`, decoys=`0` |

- **ABBA means:** `s0` **`30.95 tok/s`** → `s5` **`76.75 tok/s`** (**`2.48x`**, `86.8%` accept / `5.06 tok/step`), cleanly confirming `fb0d578160`'s `17.46 tok/s` `s0` was cold Tier-1/`mem_ready` variance.

### Per-Arm `fdinfo` VRAM & Host `MemAvailable`
| Arm | `fdinfo` Ready (`r0..r5` GiB) | Total GiB | `MemAvailable` before / ready / min / after (MiB) |
|---|---|---:|---|
| `ep4_252k_fp4_s0` | `r0=30.849, r1=30.889, r2=30.898, r3=30.937, r4=0.002, r5=0.002` | `123.577` | `4757.3 / 3467.7 / 2092.1 / 6693.6` |
| `ep4_252k_fp4_s5` | `r0=30.844, r1=30.890, r2=30.895, r3=30.855, r4=0.002, r5=0.002` | `123.488` | `6693.6 / 4836.1 / 3533.8 / 7715.9` |
| `ep4_64k_abba_s0_a` | `r0=30.848, r1=30.895, r2=30.897, r3=30.936, r4=0.002, r5=0.002` | `123.580` | `7731.4 / 5245.0 / 3539.9 / 7742.6` |
| `ep4_64k_abba_s5_a` | `r0=30.849, r1=30.885, r2=30.892, r3=30.859, r4=0.002, r5=0.002` | `123.489` | `7754.0 / 4704.1 / 3703.2 / 8025.8` |
| `ep4_64k_abba_s5_b` | `r0=30.846, r1=30.887, r2=30.895, r3=30.859, r4=0.002, r5=0.002` | `123.491` | `8039.8 / 5203.8 / 3857.5 / 8175.7` |
| `ep4_64k_abba_s0_b` | `r0=30.847, r1=30.889, r2=30.895, r3=30.936, r4=0.002, r5=0.002` | `123.571` | `8189.8 / 4818.1 / 4051.7 / 8440.8` |

## Hygiene
- Engine orphans after exit: `0` (`NO_ENGINE_PROCS`).
- Local optimization lab dirty files: `0` (pushed strictly via clean temporary sparse clone).
- `journalctl -k --after-cursor` fault delta: `0` (baseline `14`, cursor unchanged).
- `dmesg_fault_delta`: `null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`, constant-rejecting round-trip parse); zero absolute user or mount path substrings in `.json` or `.md`; validated with `tools/v211_receipt_audit.py --strict`.
