# `LFM2.5-24B-A2B` (`Q8_0`) `1×` DSpark A/B & `6× TP1` Multi-Card Burst (`steve-TURIND8-2L2T`)

- **Wave:** `b70-lfm25-24b-dspark-and-6x-tp1-burst-turind8`
- **HEAD commit:** `f4e3d0b14c00bcfce01b4e0c043e4e19aba2ec1e`
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Model:** `LFM2.5-24B-A2B-Q8_0` (`arch=lfm2moe`, MoE `64×4`, `L=40`, `HD=64`, `kv=q8`, `balanced`) + `LFM2.5-24B-A2B-DSpark-F16` (`328M`, `spec=k=5`).
- **Headline:** **`887.05 / 884.30 t/s`** aggregate decode across `6× B70 TP1` (`max_tokens=384`, `±0.3%` repeatability) and **`860.94 t/s`** sustained over **`35,058` tokens** (`max_tokens=1536`) — beating `Muse 823.44 t/s` and `3×` `DSV4.1 296.52 t/s`!

## Part 1A — `1× B70` (Card 4) HTTP `plain` (`universal_server.py`, `max_tokens=2048`)

| Prompt | Prompt Tok | `ct` | TTFT (ms) | Decode (`t/s`) | Finish | `#805` AST / Code |
|---|---:|---:|---:|---:|---|---|
| `4k` | `3,845` | `1,668` | `1,322.20` | **`145.31`** | `stop` (`616 B`) | **`24/24 AST_PASS`**, `ERR-LFM4K-3197` |
| `16k` | `15,668` | `1,196` | `5,389.30` | **`128.89`** | `stop` (`617 B`) | **`24/24 AST_PASS`**, `ERR-LFM16K-8421` |

- Load `12.02 s`, VRAM `23.921 → 24.173 GiB`, `SIGTERM` **`0.564 s`** (`rc=0`, `delta=0`).

## Part 1B — `1× B70` (Card 4) Direct `b70_engine --serve`: `plain` vs `DSpark k=5` (`G2 512`, `q8_0`, `p_min=0.000`)

| Rung | Prompt Tok | `plain` Prefill → `DSpark` | `plain` Decode → `DSpark` | **Decode Speedup** | Acceptance (`al`) | Exact Token Parity |
|---|---:|---:|---:|---:|---|---|
| `4k` | `3,809` | `3,262.1` → `2,217.4 t/s` (`0.68×`) | `144.88` → `135.52 t/s` | **`0.94×`** | `4.2583 (391/600=65.2%, avg_conf=0.7687)` | **`DIFF`** |
| `16k` | `15,632` | `2,990.7` → `1,253.2 t/s` (`0.42×`) | `129.64` → `92.39 t/s` | **`0.71×`** | `4.9135 (407/516=78.9%, avg_conf=0.8400)` | **`DIFF`** |

- **Key insight:** Despite high acceptance (`al=4.26` at `4K`, `al=4.91` at `16K`), `DSpark k=5` (`q8_0`, `p_min=0.000`) was **`0.94×` / `0.71×`** slower in decode and **`0.68×` / `0.42×`** slower in prefill than `plain` (`144.88` / `129.64 t/s`). VRAM: `23.911` (`plain`) vs `24.887 GiB` (`DSpark`).

## Part 2 — `6× TP1` Managed `cli/b70 serve` `24`-Request `Barrier(25)` Burst (`cards 0..5`, `B70_HOST_CACHE_MB=256`)

| Burst Run | `max_tokens` | HTTP `200` / `stop` | Wall (`s`) | Total `ct` | **Agg Decode** | User Decode `p50` | TTFT `p50` | Dispatch (`reps`) | `SIGTERM` |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `burst24_max384_run1` | `384` | `24/24` / `0` (`length`) | `10.39` | `9,216` | **`887.05 t/s`** | `155.72 t/s` | `4,093.1 ms` | `[4, 4, 4, 4, 4, 4]` | `1.515 s` |
| `burst24_max384_run2` | `384` | `24/24` / `0` (`length`) | `10.42` | `9,216` | **`884.30 t/s`** | `155.55 t/s` | `4,098.4 ms` | `[4, 4, 4, 4, 4, 4]` | `1.515 s` |
| `burst24_max1536` | `1536` | `24/24` / `4` (`PASS=4`) | `40.72` | `35,058` | **`860.94 t/s`** | `152.72 t/s` | `12,996.1 ms` | `[4, 4, 4, 4, 4, 4]` | `1.515 s` |

- **Per-card VRAM (`fdinfo`):** `143.436 GiB` total (`23.906 GiB`/card across `r0..r5`), zero worker resets, `0` orphans.

## Verified v2.11 CLI / Server / Template Gaps

1. **`cli/b70 plan` rejects `--draft` on `arch='lfm2moe'`** (`got arch='lfm2moe'`) and **rejects `--slots > 1`** (`Architecture 'lfm2moe' requires --slots 1; use --replicas for concurrent requests.`).
2. **`universal_server.py` rejects `--draft` post-load on `arch='lfm2moe'`** (`rc=2`) after `b70_engine` already loaded the drafter cleanly on both `1×` Card 4 (`24.80 GiB`, `11.42 s`) and `6× TP1` (`24.54 GiB`/card, `19.24–19.36 s`).
3. **`lfm2` chat template unconditionally opens `<think>`**, ignoring `reasoning_effort='none'` and `chat_template_kwargs.enable_thinking=False` (byte-identical `response_sha256` on both `4K` and `16K`).

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Post-wave memory: `MemAvailable=6,267.6 MiB` (`6.12 GiB`), `SwapFree=21,778.4 MiB` (`21.27 GiB`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
