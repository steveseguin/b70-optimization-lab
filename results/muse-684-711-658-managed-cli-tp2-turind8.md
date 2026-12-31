# Muse Glimmer 1.5 — `#684` (`muse_atem`), `#711` (Multi-Slot / DP Replicas), & `#658` Completed-EOS Follow-Up (`TurinD8`)

- **Wave:** `b70-684-711-muse-managed-cli-turind8`
- **Host:** `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70 32 GiB BMG-G31`, AMD EPYC 9015 8-core, `15 GiB` RAM, `36 GiB` swap)
- **Binary / Model:** `arcane/build/b70_engine` (`19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b`, source `dfe0b2a829`), `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` (`ded20b3bb3e98b9872a53e6e4c59b4b2e4c77d793c9559ac5c534d415addeb91`)
- **Verdict:** **`PASS` (with 2 real CLI constraints documented below) — `#684` `muse_atem` tool calling `PASS` on managed CLI `2× TP2` (`6/6 HTTP 200`, `6/6 EOS`, `6/6 PASS`) AND `TP1 --slots 8` (`8/8 HTTP 200`, `8/8 EOS`, `8/8 PASS`, `123.96 tok/s` goodput, `wr=7,754`, bit-exact post-abort parity); `#658` `pell_math` & `code_algo` BOTH `PASS` at `finish_reason=stop` (`max_tokens=2048`), with `1,119/1,119` bit-exact `Balanced == Lossless` on `pell_math`!**

## Real CLI / Architecture Constraints Discovered (Zero Source Edits)

1. **Muse Glimmer `--slots 2..16` is `TP1`-only (`1 card per replica`):** `muse_glimmer_multislot.hpp:2` and `cli/b70_cli/planner.py:2577` restrict Muse multi-slot wide batching to 1 card per replica. Passing `--cards 0,1 --slots 8` to `cli/b70 plan` fails closed: `Architecture 'muse-glimmer' requires --slots 1; use --replicas for concurrent requests.`
2. **`planner.py:2576` ignores caller `--engine` on Muse multi-slot validation:** `_validate_muse_multislot_pair(find_installed_universal_engine(), opts.slots)` checks the older installed runtime bundle (`v0.4-win57`) instead of the caller-passed `--engine arcane/build/b70_engine`, so `cli/b70 serve --engine arcane/build/b70_engine --cards 4 --slots 8 --no-vision` also fails closed even on `TP1`. *(Clean 1-line follow-up bug fix for `planner.py`!)*

## Run A: Actual Managed CLI (`cli/b70 serve`, `2× TP2` DP Replicas, Cards `0,1;2,3`, `muse_atem`)

- **Command:** `cli/b70 serve <muse> --engine arcane/build/b70_engine --cards 0,1,2,3 --replicas 2 --slots 1 --ctx 8192 --quality balanced --kv f16 --tool-dialect muse_atem` (`B70_HOST_CACHE_MB=1024`, `B70_PROF=0`)
- **`/health`:** `tool_dialect="muse_atem"`, `replicas=2`, `ready_replicas=2`, `max_concurrent_generations=2`, `kv="f16"`, `mode="balanced"`, `max_context=8192`
- **6-req mixed burst** (`2` math + `2` JSON + `2` native ATEM `tool_calls`, `max_tokens=1024`): **`6/6 HTTP 200`, `6/6 EOS`, `6/6 PASS`**, wall `22854.82 ms`, `worker_resets=0`, `orphans=[]`
- **Live `fdinfo` VRAM (`r0..r3`):** `{'r0': 12.057, 'r1': 9.816, 'r2': 12.057, 'r3': 9.816, 'r4': 0.004, 'r5': 0.004}`
- **Mid-flight TCP RST abort & recovery:** `same_pids=True` (`[1162102, 1162103] -> [1162102, 1162103]`), `resets=0`, `post_1` exact content + reasoning + `ct`, `post_2` `PASS`

## Run B: Muse `TP1` Card `4`, `--slots 8` Continuous Wide Batching + Wire-Tap (`#711` / `#684`)

- **Command:** unmodified `universal_server.py --engine-bin <wire_tap> --card 4 --cards 4 --ctx 8192 --kv f16 --mode balanced --slots 8 --tool-dialect muse_atem` (no `--vision`, `B70_HOST_CACHE_MB=1024`, `B70_PROF=0`)
- **`/health`:** `slots=8`, `max_concurrent_generations=8`, `tool_dialect="muse_atem"`, `wide_cache=true`, `cancel=1`, `wide_sampling=1`
- **8-slot concurrent mixed burst** (`3` math + `2` JSON + `3` native ATEM `tool_calls`, `max_tokens=1024`): **`8/8 HTTP 200`, `8/8 EOS`, `8/8 PASS`**, wall **`20200.27 ms`**, finished-answer goodput **`123.96 tok/s`**, **`wr_restored=7,754`** (median **`15.51 ms`** per restore!), `WN` agg decode **`64.02 tok/s`** (`peak B=8 @ 236.55 tok/s`), `@@ERR=0`, `resets=0`, `orphans=[]`
- **Live `fdinfo` VRAM (`r4`):** ready `17.252 GiB` → post `17.359 GiB`
- **Mid-flight TCP RST abort & bit-exact parity:** `same_pid=True` (`1182817`), `resets=0`, `active_slots=0`, `in_flight=0`, `@@ERR=0`, **`post_1` `100%` BIT-EXACT raw token IDs (`695t`, `first_diff_idx=None`, `sha=03980b2865b1`)**, `post_2` `PASS`

> Note: Muse Glimmer terminates chat turns on token `200008` (distinct from `@@READY` `eos=200001`).

## Run C: `#658` Completed-EOS Follow-Up (`pell_math` & `code_algo`, `Muse TP2 0,1`, `max_tokens=2048`)

| Task | Mode | HTTP | `finish_reason` | `ct` | Elapsed (ms) | Content | Pass | `sha256_csv_ascii` (12) | `Bal == Loss` |
|---|---|---|---|---|---|---|---|---|---|
| `pell_math` | `balanced` | `200` | **`stop`** | `1119` | 17832.65 | `PAIRS: (3,2), (17,12), (99,70)` | **`True`** | `f833d422d065` | **`True` (`1119/1119`)** |
| `pell_math` | `lossless` | `200` | **`stop`** | `1119` | 19086.47 | `PAIRS: (3,2), (17,12), (99,70)` | **`True`** | `f833d422d065` | **`True` (`1119/1119`)** |
| `code_algo` | `balanced` | `200` | **`stop`** | `740` | 11670.82 | `OUTPUT: [2, 5, 11, 26, 59, 40]` | **`True`** | `2f1f1cc91f8f` | `False` (`first_diff=512`) |
| `code_algo` | `lossless` | `200` | **`stop`** | `552` | 9447.35 | `OUTPUT: [2, 5, 11, 26, 59, 40]` | **`True`** | `8b2bfbf4f51a` | `False` (`first_diff=512`) |

- Prior `#658` receipt truncated `pell_math` and `code_algo` at `max_tokens=512` (`finish_reason=length`). With `max_tokens=2048`, **both tasks finish cleanly at `finish_reason=stop` and pass exact strict oracle matching on both `Balanced` and `Lossless`!**
- **Honest parity note on `code_algo`:** `Balanced` and `Lossless` match bit-exact for the first `512` reasoning tokens and diverge at index `512` (length `740` vs `552`), yet both converge to the exact oracle output `OUTPUT: [2, 5, 11, 26, 59, 40]`.

## Hygiene & Verification

- **`journalctl -k --after-cursor`:** `PRE/POST DIFF=0` (baseline fault count `14`, cursor `s=6bd30a0fa64c403f890aac797e458158;i=7bd14d;b=b687bd06aa244071a66781c6ee32399a;m=16445069b4;t=663de5b91d68d;x=4c9f37bbb965b37e`)
- **`dmesg_fault_delta`:** `null` (restricted: `Operation not permitted`)
- **Orphan processes:** `0` (`b70_engine` / `universal_server.py` / `cli/b70`)
- **Local lab repo:** clean & untouched (`0` modified files); `0` engine/server/CLI edits; `0` C++ compiles
- **JSON validation:** strict RFC 8259 (`allow_nan=False`, no `NaN`/`Infinity`); full raw token IDs saved for `wide8_tp1` (incl. abort parity) and `#658` `pell_math`/`code_algo`; zero absolute user/mount path substrings in `.json` and `.md`
