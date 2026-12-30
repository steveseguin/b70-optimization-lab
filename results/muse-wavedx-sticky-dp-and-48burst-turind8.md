# Wave DX (`709e27a4fb`) Live Proof: `6x B70` Muse Sticky DP Routing (`12x3`) & `48`-Slot `Barrier(49)` Saturation (TurinD8)

- **Wave:** `b70-wavedx-sticky-dp-muse-and-48burst-turind8`
- **Host:** `steve-TURIND8-2L2T` (`6x Intel Arc Pro B70 32 GiB BMG-G31`, AMD EPYC 9015 8-core, `15 GiB` RAM)
- **Stack:** Zero compile; HEAD `cli/b70` + `universal_server.py` (`073f08c4`, includes Wave DX `709e27a4fb`) symlink-bundled with pinned `b70_engine` (`sha256=19b0c3d90312...`).
- **Headline Result:** **Automatic leading-prefix sticky DP routing achieved `24/24` (`100%`) `sticky_hits` / `0` fallbacks** (`36/36 PASS`, `0/36` bleed, **`+49.2%` Turn 3 cached tokens**, **`-9.8%` Turn 3 wall time**), **AND** full **`48`-slot `0 ms` `Barrier(49)` saturation hit `745.73 tok/s` (`+4.4%` faster than `c5cec40faa`'s `714.43 tok/s`!)**, **`48/48 PASS`**, **`[8, 8, 8, 8, 8, 8]` balance**, **`sticky=(15, 1)`** (`sticky_fallbacks=1`), `0` resets/faults!

## Part 1 — Exact Replay: `6x B70` Muse `12x3` Multi-Turn (`eb9c5e8924` Baseline vs Wave DX)
- **Config:** `replicas=6, slots=4, ctx=32768, kv=f16, muse_atem, B70_HOST_CACHE_MB=256, reasoning_effort=low, max_tokens=512`, **NO explicit session headers**.
- **Stability & VRAM:** `same_engine_pids=True`, `resets=0→0`, `orphans=0`, `fdinfo` ready `101.130` GiB (`r0=16.855, r1=16.855, r2=16.855, r3=16.855, r4=16.855, r5=16.855`), `MemAvailable` `5541.7 / 3940.6 / 2002.7 / 4953.1` MiB.

| Turn | Baseline Cached (`eb9c5e8924`) | Wave DX Cached | Gain | Baseline Wall / TTFT | Wave DX Wall / TTFT | `d_sticky` (`hit,fb`) | Reps |
|---|---:|---:|---:|---:|---:|---|---|
| Turn `1` | `10,290` (`14.4%`) | **`10,290` (`14.4%`)** | **`+0.0%`** | `8.41s` / `6,362ms` | **`8.45s`** / `6,398ms` | `(0, 0)` | `[2, 2, 2, 2, 2, 2]` |
| Turn `2` | `29,072` (`23.7%`) | **`33,324` (`27.1%`)** | **`+14.6%`** | `12.37s` / `9,277ms` | **`12.36s`** / `9,219ms` | `(12, 0)` | `[4, 4, 4, 4, 4, 4]` |
| Turn `3` | `27,393` (`15.7%`) | **`40,872` (`23.5%`)** | **`+49.2%`** | `20.05s` / `14,103ms` | **`18.09s`** / `13,979ms` | `(12, 0)` | `[6, 6, 6, 6, 6, 6]` |

> **Why Wave DX + Wave DW are multiplicative:** Wave DX's Python routing kept **100%** of Turns 2 & 3 on their exact warm DP replica (`sticky_hits=24, sticky_fallbacks=0`). The remaining Turn-2/3 misses (e.g. `muse_00,02,03,05,06,07` restoring Turn 1's `~5.95K` prefix instead of Turn 2's `~10.2K` prefix) come from `b70_engine`'s single-card `wide_cache` retention when 2 sessions share a card — exactly what Wave DW's radix KV retention addresses.

## Part 2 — Exact Replay: `6x B70` Muse `48`-Slot `0 ms` `Barrier(49)` Saturation (`c5cec40faa` vs Wave DX)
| Metric | Prior Baseline (`c5cec40faa`) | Wave DX (`max_tokens=1024`) | Delta |
|---|---:|---:|---:|
| HTTP 200 / PASS | `48/48` / `48/48` | **`48/48` / `48/48`** | `0` regression |
| Wall Time / Prompt / Comp Toks | — | `22.65 s` / `64,336` / `16,893` | — |
| Aggregate Decode Goodput | `714.43 tok/s` | **`745.73 tok/s`** | **`+4.4%`** |
| `e2e_input_goodput_tok_s` (NOT isolated PF) | — | `2,840.08 tok/s` | — |
| Replica Balance | `[8, 8, 8, 8, 8, 8]` | **`[8, 8, 8, 8, 8, 8]`** | Exact symmetry |
| `sticky_hits` / `sticky_fallbacks` | N/A | **`15` / `1`** | Saturation fallback active! |
| `fdinfo` VRAM Ready / Post (`r0..r5` GiB) | — | `103.572` / `104.214` GiB | `resets=0→0` |

> *Side-note:* An initial `max_tokens=384` run before matching `c5cec40faa`'s `max_tokens=1024` hit `48/48 HTTP 200`, `880.53 tok/s`, `sticky=(14, 2)`, `30/48 PASS` (18 truncated at `384t`).

## Hygiene
- Engine orphans after exit: `0` (`NO_ENGINE_PROCS`).
- Local optimization lab dirty files: `0` (pushed strictly via clean temporary sparse clone).
- `journalctl -k --after-cursor` fault delta: `0` (baseline `14`, cursor unchanged).
- `dmesg_fault_delta`: `null` (`Operation not permitted`).
- Strict RFC 8259 JSON (`allow_nan=False`, constant-rejecting round-trip parse); zero absolute user or mount path substrings in `.json` or `.md`; validated with `tools/v211_receipt_audit.py --strict`.
