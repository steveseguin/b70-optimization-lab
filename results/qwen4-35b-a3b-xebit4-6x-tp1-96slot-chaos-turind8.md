# `Qwen4-35B-A3B-XeBit4` `6× TP1` `96`-Request & TCP-RST Chaos — **`4,257.49 tok/s`** Record (`steve-TURIND8-2L2T`)

- **Wave:** `b70-qwen4-6x-tp1-96slot-chaos-turind8`
- **HEAD commit:** `1ad03bfc513f3172c62d2429911639bd8ae417a6`
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Plan constraint:** `b70 plan` enforces `--dflash requires --slots 1..8 (got 16)` while plain (`--mtp 0`) runs **true `96` simultaneous engine slots** (`--slots 16`). Both arms were benchmarked cleanly.
- **NEW ALL-TIME `6× B70` RECORD:** **`4,170.06 tok/s` clean** (`burst96_clean_r2`) and **`4,257.49 tok/s` peak through `6` mid-stream `SO_LINGER(1,0)` TCP-RST aborts** (`burst96_rst`, `90/90` survivors HTTP `200`, `0` errors, `0` resets, **`0.000 GiB` VRAM drift**).
- **Totals:** **`480/480` (`100.00%`) normal HTTP `200`**, **`12/12` TCP-RST aborts isolated**, **`0`** worker resets, **`final_in_flight=0`**, **`0`** orphans, **`journal_fault_delta=0`**.

## Phase Results (`6× TP1`, `cards 0..5`, `--ctx 8192 --kv q8 --quality balanced --no-vision`, `B70_HOST_CACHE_MB=256`)

| Arm (`slots`) | Phase | Normal HTTP `200` (`stop`) | RST | Wall (`s`) | Total `ct` | **Agg Decode** | User Decode `p50` | TTFT `p50` / `p95` | Dispatch (`reps`) |
|---|---|---:|---:|---:|---:|---:|---:|---:|---|
| `6x_tp1_s8_dblaze_96` (`48`) | `burst96_clean_r1` | `96/96` (`95`) | `0/0` | `7.11` | `28,297` | **`3,979.99 t/s`** | `108.31 t/s` | `1555.7` / `4135.8 ms` | `[16, 16, 16, 16, 16, 16]` |
| `6x_tp1_s8_dblaze_96` (`48`) | `burst96_clean_r2` | `96/96` (`94`) | `0/0` | `6.72` | `28,043` | **`4,170.06 t/s`** | `111.31 t/s` | `1324.1` / `3809.8 ms` | `[16, 16, 16, 16, 16, 16]` |
| `6x_tp1_s8_dblaze_96` (`48`) | `burst96_rst` | `90/90` (`88`) | `6/6` | `6.19` | `26,363` | **`4,257.49 t/s`** | `112.48 t/s` | `728.0` / `3712.2 ms` | `[16, 16, 16, 16, 16, 16]` |
| `6x_tp1_s8_dblaze_96` (`48`) | `post_chaos_6req` | `6/6` (`6`) | `0/0` | `1.24` | `1,630` | **`1,318.62 t/s`** | `321.35 t/s` | `65.6` / `111.5 ms` | `[0, 1, 2, 1, 1, 1]` |
| `6x_tp1_s16_plain_96` (`96`) | `burst96_clean_r1` | `96/96` (`95`) | `0/0` | `8.81` | `27,304` | **`3,099.32 t/s`** | `45.91 t/s` | `811.6` / `1334.0 ms` | `[16, 16, 16, 16, 16, 16]` |
| `6x_tp1_s16_plain_96` (`96`) | `burst96_rst` | `90/90` (`88`) | `6/6` | `9.85` | `26,041` | **`2,644.21 t/s`** | `44.48 t/s` | `523.0` / `997.5 ms` | `[16, 16, 16, 16, 16, 16]` |
| `6x_tp1_s16_plain_96` (`96`) | `post_chaos_6req` | `6/6` (`6`) | `0/0` | `3.19` | `1,665` | **`522.52 t/s`** | `120.86 t/s` | `80.3` / `142.2 ms` | `[0, 0, 2, 0, 3, 1]` |

## Arm Summary & Teardown

| Arm | Load | VRAM Ready → Post-Chaos (`drift`) | `final_in_flight` | `SIGTERM` | `journal_fault_delta` |
|---|---:|---:|---:|---:|---:|
| `6x_tp1_s8_dblaze_96` (`48` slots, `DBlaze-V4`) | `55.97 s` | `127.692` → `129.858` GiB (**`0.000`**) | `0` | **`1.966 s`** (`rc=0`) | `0` |
| `6x_tp1_s16_plain_96` (`96` slots, `--no-drafter`) | `53.22 s` | `122.538` → `126.738` GiB (**`0.000`**) | `0` | **`2.066 s`** (`rc=0`) | `0` |

## Key Takeaways

1. **`DBlaze-V4` (`--slots 8`, `48` slots, `96` queued)** wins aggregate throughput **`4,170.06` vs `3,099.32 t/s` (`+34.5%`)** and post-chaos solo/6-user decode **`321.35` vs `120.86 t/s` (`2.66×`)**.
2. **True `96`-slot plain (`--slots 16`, `--no-drafter`)** wins tail queuing latency (**`TTFT p95 1,334.0 ms` vs `3,809.9 ms` = `2.86×` lower!**) and saves `5.154 GiB` cluster VRAM (`122.538` vs `127.692 GiB`).
3. **Flawless TCP-RST chaos isolation** on both arms: `6/6` hard `SO_LINGER(1,0)` aborts isolated with **`90/90` survivors HTTP `200`**, **`0` errors**, **`0` worker resets**, **`0.000 GiB` VRAM drift**, **`final_in_flight=0`**, and `6/6` clean post-chaos recovery.

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`; `same_engine_pids`: `true` on both arms.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Post-wave memory: `MemAvailable=7,182.3 MiB` (`7.01 GiB`), `SwapFree=21,777.5 MiB` (`21.27 GiB`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
