# `6× B70 EP6` DeepSeek-V4.1 `auto-DSpark k=5` vs `plain (--no-drafter)` `#805` A/B (`steve-TURIND8-2L2T`)

- **Wave:** `b70-dsv41-ep6-dspark-vs-plain-coding-turind8`
- **HEAD commit:** `739446f5809e9ca4fb73e6d424e07bc381a71a9b`
- **Pinned `b70_engine` SHA-256:** `19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b` (zero compiles, zero repo edits)
- **Config:** `DeepSeek-V4.1-Flash-1214-UD-IQ2_XXS`, `6× B70 EP6` (`cards 0..5`), `--slots 1 --ctx 131072 --kv fp4 --quality balanced --tool-dialect deepseek_dsml`, `B70_HOST_CACHE_MB=512`, `temperature=0.0`, `max_tokens=1024`.
- **Result:** **`12/12` PASS**, **`6/6` (`100%`) exact bit-for-bit `response_sha256` greedy parity**, **`6/6` `ShardAllocator` `AST_PASS` (`24/24` vectors)**, **`6/6` DSML `CONTRACT_PASS`**, **`3.10×–3.76×` HTTP E2E decode speedup** (**`1.17×–2.38×`** total cold prefill+decode wall speedup), **`journal_fault_delta=0`**.

## Head-to-Head (`plain` vs `auto-DSpark k=5`)

| Rung / Turn | Prompt Tok (`cached`) | `ct` | `plain` Decode | `DSpark k=5` Decode | **Decode Speedup** | `plain` → `DSpark` Total (ms) | **E2E Speedup** | Greedy SHA Match |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| `4k_codegen` | `4,087` (`0`) | `210` | `37.52 t/s` | **`140.96 t/s`** | **`3.76×`** | `8,045.8` → `3,434.3` | **`2.34×`** | **`EXACT`** (`dc7132b4ca`) |
| `4k_dsml` | `3,984` (`0`) | `217` | `38.10 t/s` | **`142.20 t/s`** | **`3.73×`** | `7,116.6` → `2,985.7` | **`2.38×`** | **`EXACT`** (`e7aed3858e`) |
| `32k_codegen` | `31,926` (`0`) | `210` | `36.22 t/s` | **`135.82 t/s`** | **`3.75×`** | `14,658.0` → `10,455.6` | **`1.40×`** | **`EXACT`** (`dc7132b4ca`) |
| `32k_dsml` | `31,823` (`413`) | `165` | `36.50 t/s` | **`126.82 t/s`** | **`3.47×`** | `13,270.7` → `10,085.8` | **`1.32×`** | **`EXACT`** (`0ba6a0a1c5`) |
| `64k_codegen` | `63,434` (`413`) | `210` | `35.02 t/s` | **`128.57 t/s`** | **`3.67×`** | `23,428.0` → `19,101.5` | **`1.23×`** | **`EXACT`** (`dc7132b4ca`) |
| `64k_dsml` | `63,331` (`413`) | `165` | `35.34 t/s` | **`109.71 t/s`** | **`3.10×`** | `22,156.1` → `19,014.5` | **`1.17×`** | **`EXACT`** (`f02e94b822`) |

> **Cache note:** A shared `413`-token system+tools prefix matched identically on both arms for `32k_dsml`, `64k_codegen`, and `64k_dsml` (zero A/B skew). All repository content was cold.

## Arm Summary & Teardown

| Arm | Spec | Load | VRAM Ready → Post (`fdinfo`) | `MemAvailable` before → min → after | `SIGTERM` | `journal_fault_delta` |
|---|---|---:|---:|---:|---:|---:|
| `plain` | `none` (`--no-drafter`) | `44.08 s` | `159.366` → `159.680` GiB (`+0.314`) | `4037.1` → `1216.5` → `7514.3 MiB` | **`1.715 s`** (`rc=0`) | `0` |
| `dspark_k5` | `dspark(k=5)` | `48.10 s` | `168.411` → `168.675` GiB (`+0.264`) | `7514.3` → `2110.9` → `8192.4 MiB` | **`1.715 s`** (`rc=0`) | `0` |

- **Drafter VRAM delta:** `+9.045 GiB` across 6 cards (`168.411 - 159.366 GiB`).

## Hygiene

- `zero_repo_edits`: `true`; `zero_compiles`: `true`; local lab dirty files: `0`; `orphans_after_exit`: `0`; `same_engine_pids`: `true` on both arms.
- `journalctl -k --after-cursor` (baseline index `i=7be3d1`): **`journal_fault_delta=0`**. `dmesg_fault_delta=null` (`Operation not permitted` for unprivileged user).
- Post-wave memory: `MemAvailable=8,224.5 MiB` (`8.03 GiB`), `SwapFree=21,296.8 MiB` (`20.80 GiB`).
- Strict RFC 8259 JSON (`allow_nan=False`), zero absolute user or mount path substrings in both artifacts.
