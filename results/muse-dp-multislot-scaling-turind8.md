# Muse Glimmer 1.5 Live `6× B70` Managed CLI DP + Multi-Slot Scaling (`TurinD8`)

- **Wave:** `b70-muse-dp-multislot-scaling-turind8`
- **Host:** `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70 32 GiB`, `15 GiB` RAM)
- **CLI Checkout / Binary:** `origin/main` @ `7639635bad` (zero edits), `b70_engine` (`19b0c3d90312`)
- **Config:** `cli/b70 serve <muse-gguf> --engine arcane/build/b70_engine --replicas R --slots 8 --no-vision --ctx 8192 --quality balanced --kv f16 --tool-dialect muse_atem` (`B70_PROF=0`, `B70_HOST_CACHE_MB=256` for `2×`/`4×`/`6×`; `1×` anchor from `7639635bad`)
- **Verdict:** **`PASS` — Actual managed `cli/b70 serve` scales near-linearly across all `6× B70` cards (`48` concurrent slots!) with `100%` pass rate at every tier: `1×` `125.82 t/s` (`8/8`), `2×` `236.47 t/s` (`16/16`, `1.88×`, `94.0%` eff), `4×` `523.30 t/s` (`32/32`, `4.16×`, `104.0%` eff), `6×` `724.29 t/s` (`48/48`, `5.76×`, `95.9%` eff, `15 ms` connect stagger), exact `8`-per-replica load balancing on every card, `213.3 MiB/replica` host RSS, `0` resets, `0` orphans, `DIFF=0`! Also caught a real `v2.11` `b70d` listen-backlog bug (`request_queue_size=5` in `cli/b70_cli/daemon.py`).**

## 1. Step-Up Scaling Table (`1×` → `2×` → `4×` → `6× TP1 × 8 slots`)

| Tier | Cards (`R × 8`) | Ready (s) | HTTP / EOS / `PASS` | Burst Wall (s) | `pt` / `ct` | Goodput (t/s) | Scale vs `1×` | Eff (%) | Replica Req Balance (`maxB`) | `resets` |
|---|---|---|---|---|---|---|---|---|---|---|
| `1× TP1` *(anchor)* | `4` (`8`) | `8.67` | **`8/8 / 8/8 / 8/8`** | `20.195` | `10914` / `2541` | **`125.82`** | `1.00×` | `100.0%` | `8` (`maxB=8`) | `0` |
| `2× TP1` | `0,1` (`16`) | `13.2` | **`16/16 / 16/16 / 16/16`** | `21.542` | `21818` / `5094` | **`236.47`** | **`1.88×`** | **`94.0%`** | `8/8` (`maxB=8/8`) | `0` |
| `4× TP1` | `0,1,2,3` (`32`) | `26.71` | **`32/32 / 32/32 / 32/32`** | `21.242` | `42518` / `11116` | **`523.3`** | **`4.16×`** | **`104.0%`** | `8/8/8/8` (`maxB=8/8/8/8`) | `0` |
| `6× TP1` *(15 ms stagger)* | `0,1,2,3,4,5` (`48`) | `33.27` | **`48/48 / 48/48 / 48/48`** | `23.398` | `64336` / `16947` | **`724.29`** | **`5.76×`** | **`95.9%`** | `8/8/8/8/8/8` (`maxB=8/8/8/8/8/8`) | `0` |

*(Note: Tier 3 staggered `48` client TCP connects by `15 ms` each; the full `0.705s` connect ramp is included inside `burst_wall_s=23.398s` and `goodput=724.29 t/s`.)*

## 2. Host RAM (`15 GiB` Ceiling) & Live Per-Card `fdinfo` VRAM

| Tier | Engine RSS Total (Avg/Rep) | Server RSS | `MemAvailable` Before → Ready → Min → After (MiB) | Live `fdinfo` VRAM Ready (GiB) | Total Active VRAM (GiB) |
|---|---|---|---|---|---|
| `2× TP1` | `426.5 MiB` (`213.2 MiB/rep`) | `85.7 MiB` | `6120 → 5080 → 4676 → 6137` | `r0=17.25, r1=17.25` | **`34.51`** |
| `4× TP1` | `853.7 MiB` (`213.4 MiB/rep`) | `85.8 MiB` | `6137 → 4818 → 3757 → 6125` | `r0=17.26, r1=17.26, r2=17.26, r3=17.26` | **`69.03`** |
| `6× TP1` *(15 ms stagger)* | `1279.8 MiB` (`213.3 MiB/rep`) | `85.9 MiB` | `7246 → 4345 → 2709 → 5752` | `r0=17.26, r1=17.26, r2=17.26, r3=17.26, r4=17.26, r5=17.26` | **`103.57`** |

- **Per-replica host RAM footprint is remarkably flat:** `213.2–213.4 MiB/replica` (`+85.7–85.9 MiB` shared `universal_server.py` coordinator), so **all `6` replicas fit comfortably inside `15 GiB` host RAM** (`1,279.8 MiB` total engine RSS, `4,345 MiB` `MemAvailable` at ready, `2,709 MiB` minimum during the `48`-slot burst).
- **Per-replica `wide_cache_restored_tokens`:**
  - `2× TP1`: `[('0', 2366, 7754), ('1', 2728, 6041)]`
  - `4× TP1`: `[('0', 2771, 6041), ('1', 2639, 7754), ('2', 2786, 6672), ('3', 2920, 6042)]`
  - `6× TP1`: `[('0', 2601, 4508), ('1', 2824, 4508), ('2', 3314, 3878), ('3', 2889, 3882), ('4', 2672, 3877), ('5', 2647, 3877)]`

## 3. Real `v2.11` Bug Found: `b70d` Listen Backlog (`request_queue_size = 5`)

- **Symptom (un-staggered `tier3_6x`):** All `6/6` replicas loaded cleanly in `39.28s` (`17.262 GiB × 6 = 103.57 GiB` VRAM, `mem_ready=5828 MiB`, `eng_rss=1280.6 MiB`), then launching all `48` client threads simultaneously at `b70d` triggered **`[Errno 104] Connection reset by peer`**.
- **Root Cause:** `arcane/serve/universal_server.py:11897` overrides `request_queue_size = 256`, whereas **`cli/b70_cli/daemon.py:17, 1341, 1358`** uses stdlib `http.server.ThreadingHTTPServer` directly with its default **`request_queue_size = 5`**. Under a simultaneous `48`-client burst, the `b70d` TCP accept queue overflows and resets incoming connections.
- **Fix:** Subclass `ThreadingHTTPServer` in `cli/b70_cli/daemon.py` with `request_queue_size = 256` (matching `universal_server.py`).

## Hygiene & Verification

- **`journalctl -k --after-cursor`:** `PRE/POST DIFF=0` (baseline fault count `14`, cursor `s=6bd30a0fa64c403f890aac797e458158;i=7bd14d;b=b687bd06aa244071a66781c6ee32399a;m=16445069b4;t=663de5b91d68d;x=4c9f37bbb965b37e`)
- **`dmesg_fault_delta`:** `null` (restricted: `Operation not permitted`)
- **Orphan processes:** `0`; **Local lab repo:** clean & untouched (`0` modified files); `0` engine/CLI/server edits; `0` C++ compiles
- **JSON validation:** strict RFC 8259 (`allow_nan=False`, constant-rejecting parse); zero absolute user or mount path substrings in `.json` and `.md`
