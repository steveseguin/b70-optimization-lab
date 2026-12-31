# Muse Glimmer 1.5 Un-Staggered `0 ms` `Barrier(48)` Live `6× B70` Burst Verification (`TurinD8`)

- **Wave:** `b70-daemon-48burst-turind8`
- **Host:** `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70 32 GiB`, `15 GiB` RAM)
- **CLI Checkout / Fix:** `origin/main` @ `81b773b28f` (includes Wave DE `7fef75fe37`: `cli/b70_cli/daemon.py:1342` `request_queue_size = 256`)
- **Binary / Model:** `b70_engine` (`19b0c3d90312`), `Muse-Glimmer-1.5-30B-INT4-Q4_K` (`balanced`, `kv=f16`, `slots=8/rep`, `replicas=6`, `--no-vision`, `tool_dialect=muse_atem`, `B70_HOST_CACHE_MB=256`, `B70_PROF=0`)
- **Verdict:** **`PASS` — Wave DE (`7fef75fe37`) completely eliminates the `b70d` `Errno 104` burst reset bug! Under a true `0 ms`-stagger `threading.Barrier(49)` simultaneous `48`-thread burst, actual managed `cli/b70 serve` clears `48/48 HTTP 200 / EOS/TC / PASS` with `0` `ConnectionResetError`, `0` other errors, `wall=23.584s`, `714.43 tok/s` goodput (`5.68×` vs `1×` `125.82 t/s`, `94.6%` eff, `-9.86 t/s` vs prior `15 ms`-staggered `724.29 t/s`), exact `8/8/8/8/8/8` balance (`maxB=8/8/8/8/8/8`), `0` resets, `0` orphans, `DIFF=0`!**

## Before vs After Wave DE (`7fef75fe37`)

| Run | Stagger | `b70d` Backlog | HTTP / EOS / `PASS` | `Errno 104` | Wall (s) | `ct` | Goodput (t/s) | Scale vs `1×` (`Eff`) | Balance (`maxB`) | `resets` |
|---|---|---|---|---|---|---|---|---|---|---|
| Pre-fix un-staggered *(`bf705ae6`)* | `0 ms` | `5` *(stdlib default)* | `0/48 / 0/48 / 0/48` | **`RST`** (`[Errno 104]`) | — | `0` | — | — | — | — |
| Pre-fix staggered *(`bf705ae6`)* | `15 ms` | `5` *(stdlib default)* | `48/48 / 48/48 / 48/48` | `0` | `23.398` | `16947` | **`724.29`** | `5.76×` (`95.9%`) | `8/8/8/8/8/8` (`8×6`) | `0` |
| **Post-fix `Barrier(48)`** *(`81b773b2`)* | **`0 ms`** | **`256`** | **`48/48 / 48/48 / 48/48`** | **`0`** | **`23.584`** | **`16849`** | **`714.43`** | **`5.68×` (`94.6%`)** | **`8/8/8/8/8/8`** (`8/8/8/8/8/8`) | **`0`** |

## Resource & Per-Replica Summary (`Post-Fix Barrier(48)`)

- **Startup:** `33.35s` to all `6/6` replicas ready (`same_engine_pids=True`)
- **Live `fdinfo` VRAM:** `17.262 GiB × 6 = 103.572 GiB` total across `r0..r5`
- **Host RAM (`15 GiB` ceiling):** `eng_rss=1272.6 MiB` (`212.1 MiB/rep`), `srv_rss=85.8 MiB`, `MemAvailable: 7118 → 5133 (min 3288) → 6789 MiB`
- **Per-replica `(card, reqs, tokens_generated, max_batch, wr_restored)`:** `[('0', 8, 3220, 8, 6492), ('1', 8, 2686, 8, 5590), ('2', 8, 3063, 8, 4508), ('3', 8, 3143, 8, 4331), ('4', 8, 2903, 8, 4509), ('5', 8, 1834, 8, 8565)]`

## Hygiene & Verification

- **`journalctl -k --after-cursor`:** `PRE/POST DIFF=0` (baseline fault count `14`, cursor `s=6bd30a0fa64c403f890aac797e458158;i=7bd14d;b=b687bd06aa244071a66781c6ee32399a;m=16445069b4;t=663de5b91d68d;x=4c9f37bbb965b37e`)
- **`dmesg_fault_delta`:** `null` (restricted: `Operation not permitted`)
- **Orphan processes:** `0`; **Local lab repo:** clean & untouched (`0` modified files); `0` engine/CLI/server edits; `0` C++ compiles
- **JSON validation:** strict RFC 8259 (`allow_nan=False`, constant-rejecting parse); zero absolute user or mount path substrings in `.json` and `.md`
