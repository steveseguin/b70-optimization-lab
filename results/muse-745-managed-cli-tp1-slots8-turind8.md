# Muse Glimmer 1.5 `#745` Live Managed CLI `TP1 --slots 8` Verification (`TurinD8` Card 4)

- **Wave:** `b70-745-live-muse-tp1-slots8-turind8`
- **Host:** `steve-TURIND8-2L2T` (Card 4: `0000:a3:00.0`, `r4`; `r0..r3, r5` untouched at `0.002 GiB`)
- **CLI Checkout:** `origin/main` @ `586913a290` (Wave DC `#745` fix, zero edits)
- **Explicit Engine Binary:** `arcane/build/b70_engine` (`19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b`)
- **Verdict:** **`PASS` — Wave DC (`586913a290`) cleanly resolves `#745` while keeping older installed bundle `b70-runtime-v0.4-win57-bmg_g31-ubuntu2404-x86_64` untouched: explicit `--engine` classifies `worker.effective_cap=16, xe_lpg=False, server.effective_cap=16`; actual managed `cli/b70 serve --cards 4 --slots 8 --no-vision` reaches `/health` ready in `8.67s` (`slots=8`, `max_concurrent_generations=8`, `tool_dialect=muse_atem`, `wide_cache=true`), clears `8/8 HTTP 200 / EOS/TC / PASS` at `125.82 tok/s` finished-answer goodput (`max_batch_seen=8`, `wr_restored=7754`), `0` resets, `0` orphans, `DIFF=0`; both negative controls (`TP2 --slots 8` and `TP1 --slots 17`) fail closed (`rc=1`)!**

## 1. `planner.py` Classification (Precedence vs Untouched Installed Bundle)

| Target | Basename / Relative Path | SHA-256 (prefix) | `worker.effective_cap` | `worker.xe_lpg` | `server.effective_cap` | Resolved Server Root |
|---|---|---|---|---|---|---|
| Installed bundle (untouched) | `b70-runtime-v0.4-win57-bmg_g31-ubuntu2404-x86_64` / `b70_engine` | `45b3f2347cf9` | `0` | `False` | `1` | *(legacy bundle)* |
| Explicit `--engine` | `arcane/build/b70_engine` | `19b0c3d90312` | **`16`** | **`False`** | **`16`** | `arcane` (`arcane/serve/universal_server.py`, `3e07465ef794`) |

- `_validate_muse_multislot_pair(explicit_engine, 8)`: **`OK`**
- `_validate_muse_multislot_pair(explicit_engine, 17)`: fails closed (`supports --slots 1..16 (got 17)`)

## 2. Live Managed `cli/b70 serve` on Card 4 (`--cards 4 --slots 8 --no-vision`)

Command: `cli/b70 serve <muse-gguf> --engine arcane/build/b70_engine --cards 4 --slots 8 --no-vision --ctx 8192 --quality balanced --kv f16 --tool-dialect muse_atem --allow-unauthenticated -y` (`B70_HOST_CACHE_MB=1024`, `B70_PROF=0`).

### `/health` Verification

| Field | Ready Value | Post-Burst Value |
|---|---|---|
| `status` / `replica_status[0].ready` | `ready` / **`True`** | `ready` / **`True`** |
| `slots` / `max_concurrent_generations` | **`8`** / **`8`** | `8` / `8` |
| `tool_dialect` | **`muse_atem`** | `muse_atem` |
| `replica_status[0].wide_cache` | **`True`** (`caps=1`) | `True` (`restored=7754`) |
| `kv` / `mode` / `cards` / `tp` | `f16` / `balanced` / `4` / `1` | `pci_bdfs=0000:a3:00.0` |
| `active_slots` / `worker_resets` | `0` / `0` | **`0`** / **`0`** |
| `max_batch_seen` / `tokens_generated` | `0` / `0` | **`8`** / **`2541`** |

- **Burst summary:** `8/8 HTTP 200`, `8/8` clean finish (`stop`/`tool_calls`), **`8/8 PASS`**, burst wall **`20.195s`**, `pt=10914`, `ct=2541`, **`goodput=125.82 tok/s`**, `same_engine_pid=True` (`[1214553]`).
- **Live `fdinfo` VRAM:** Ready `r4=17.252 GiB` / Peak `r4=17.359 GiB` (all other GPUs `r0..r3, r5 = 0.002 GiB`).

### Per-Request Results (`max_tokens=1024, temperature=0`)

| `req_id` | Kind | HTTP | Finish | Latency (ms) | `pt` | `ct` | Pass |
|---|---|---|---|---|---|---|---|
| `j00` | `json` | `200` | `stop` | 14490.8 | `1180` | `354` | **`True`** |
| `j01` | `json` | `200` | `stop` | 20191.16 | `1183` | `553` | **`True`** |
| `m00` | `math` | `200` | `stop` | 15811.79 | `1116` | `400` | **`True`** |
| `m01` | `math` | `200` | `stop` | 12994.32 | `1112` | `320` | **`True`** |
| `m02` | `math` | `200` | `stop` | 13560.54 | `1125` | `335` | **`True`** |
| `t00` | `tool` | `200` | `tool_calls` | 9383.01 | `1733` | `195` | **`True`** |
| `t01` | `tool` | `200` | `tool_calls` | 9482.43 | `1732` | `193` | **`True`** |
| `t05` | `tool` | `200` | `tool_calls` | 9281.72 | `1733` | `191` | **`True`** |

## 3. Positive & Negative Controls (`cli/b70 plan` @ `586913a290`)

| Case | Expected `rc` | Observed `rc` | Result | Output (scrubbed) |
|---|---|---|---|---|
| `tp1_cards4_slots8_novision_positive` | `0` | `0` | **`PASS`** | `1xB70 Xe2 native (card 4, muse-glimmer, kv=f16, slots=8)` |
| `tp2_cards01_slots8_novision_negative` | `1` | `1` | **`PASS`** | `b70 error: Muse Glimmer --slots > 1 requires 1 card per replica` |
| `tp1_cards4_slots17_novision_negative` | `1` | `1` | **`PASS`** | `b70 error: This Muse Glimmer worker (<path>) supports --slots 1..16 (got 17); select a matching Arcane bundle (both worker and universal_server.py) or use --rep` |

## Hygiene & Verification

- **`journalctl -k --after-cursor`:** `PRE/POST DIFF=0` (baseline fault count `14`, cursor `s=6bd30a0fa64c403f890aac797e458158;i=7bd14d;b=b687bd06aa244071a66781c6ee32399a;m=16445069b4;t=663de5b91d68d;x=4c9f37bbb965b37e`)
- **`dmesg_fault_delta`:** `null` (restricted: `Operation not permitted`)
- **Orphan processes:** `0`; **Local lab repo:** clean & untouched (`0` modified files); `0` engine/CLI/server edits; `0` C++ compiles
- **JSON validation:** strict RFC 8259 (`allow_nan=False`, constant-rejecting parse); zero absolute user or mount path substrings in `.json` and `.md`
