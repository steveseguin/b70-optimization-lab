# Wave-73D2 — IKC Phase 2D Part 2 Receipt

- **Date (UTC):** 2026-12-29
- **Base commit:** `3554a360ffdd1ac90a1c2b3a35611a9f0a7aebe2`
- **models:** `opus=W73D2 kimi=W73D2 astra=W73D2 carbon=W73D2`
- **playbook:** `no-change(live device-timestamp instrumentation across inkling2/deepseek41/mla_moe/ltx25/minimax_h3 and Phase 2 Ledger v2 closure; no kernel arithmetic or tile changes)`

## Summary

Wave-73D2 closes IKC Phase 2's live device-timestamp measurement gaps (`dense`, `mla_moe`, `inkling2`, `deepseek41` `6× B70 EP=6`, `ltx25`, `minimax_h3`), builds `results/ikc-ledgers-phase2-v2.json` with **`11/12` Lossless + `11/12` Opt-In** measured `T_total_dev` (preserving the `nemochonk` host-RAM waiver and keeping frozen `results/ikc-ledgers-phase2-v1.json` byte-identical), and passes **Codex Astra 6.3 `xhigh` R1→R7 (`BLOCK 2/21/8 → PASS 0/0/0`)**.

- **Fleet note (3-machine split):** Per the 2026-12-29 Fleet Coordination Addendum, IKC Phase 3 (Tier B / Vulkan / ROCm-CUDA) and Phase 4 (`llama.cpp` SYCL) are **handed off to `steve-b70s`** (not abandoned). Zero off-limits `steve-b70s` or Windows files were touched. Next on this host: **Wave-73E (`ikc-v0.9-internal`)** → `arcane-v2.9-universal` → `Hy4.1-flash` (`#649`) → `6×` DeepSeek-V4.1-Flash.

## Binaries & `.ze_info` Audit

| Binary | SHA-256 | Images / Kernels | Spills / Priv / PTMB | Delta |
|---|---|---:|---|---|
| `b70_engine` | `69fc0a8ec68ee67c2327e76d42578cbb397e0714097f9191d3438a3f11e15675` | `71 / 6423` | `6 / 19 / 31` | `+0/+0/+0`, `new_or_changed=[]` |
| `arcane_ltx25` | `377732db751e1ea1c8bbb8e7ea9972d7cc81c30cbb1949d7bf45ff40b6a917b5` | `59 / 59` | `0 / 0 / 0` | clean |
| `arcane_minimax_h3` | `1e47deed8fed39b8e6605c68122f5b9dbadd2d00d6943a6de6b7652e1a8fb9a7` | `56 / 56` | `0 / 0 / 0` | clean |
| `arcane_tokenizer` | `e3fac7e64aa716104879c24123fc1a67f76cfcfdbd95ee268163d0fffec3d99d` | host-only | n/a | byte-identical to W73C |

## Live Solo-GPU Capture (`24/24` Runs, `TOTAL_NEW_GPU_FAULTS=0`, `TOTAL_NEW_JOURNAL_ERRORS=0`)

All 4 staged runs exited `rc=0`, `ok=True`, `aborted=False`, `journal_available=True`, `incomplete_steps=0`, `prof0 prof_lines=0`, and matched Phase 0c `TOKENS` SHA-256 on all 4 Lossless LLMs (`dense 75e33eabdad8`, `mla_moe 0eae37e6d027`, `inkling2 83cbd502fc31`, `deepseek41 38602f854398`). Video runs (`ltx25`, `minimax_h3`) verified matching `prof0 == prof1` `output_hashes` and `receipt_ok=True`; `minimax_h3` ran wrapped in canonical `mem-watchdog.sh <pid> 2048 <log>` with `4096 MiB` preflight floor.

| Family | Ledger | `t_total_dev_ms_step` | Extra Device Spans / Parity | Status |
|---|---|---:|---|---|
| `dense` | Lossless | `5.347` | `75e33eabdad8` (`p0=0, p1=49`) | `measured_phase2d2_graphprof_decode_span_dense_decode` |
| `dense` | Opt-In | `5.533` | `75e33eabdad8` (`p0=0, p1=51`) | `measured_phase2d2_graphprof_decode_span_dense_decode` |
| `mla_moe` | Lossless | `9.663` | `0eae37e6d027` (`p0=0, p1=73`) | `measured_phase2d2_graphprof_decode_span_mla_moe_decode` |
| `mla_moe` | Opt-In | `9.647` | `0eae37e6d027` (`p0=0, p1=71`) | `measured_phase2d2_graphprof_decode_span_mla_moe_decode` |
| `inkling2` | Lossless | `18.230` | `83cbd502fc31` (`p0=0, p1=119`) | `measured_phase2d2_inkling_dominant_device_span_inkling_verify` |
| `inkling2` | Opt-In | `16.187` | `83cbd502fc31` (`p0=0, p1=121`) | `measured_phase2d2_inkling_dominant_device_span_inkling_verify` |
| `deepseek41` (`6× B70 EP=6`) | Lossless | `40.761` | `38602f854398`, `h2d=None`, `cw=None` (`p0=0, p1=3`) | `measured_phase2d2_dsv41_dominant_device_span_dsv41_verify` |
| `deepseek41` (`6× B70 EP=6`) | Opt-In | `31.969` | `38602f854398`, `h2d=None`, `cw=None` (`p0=0, p1=4`) | `measured_phase2d2_dsv41_dominant_device_span_dsv41_verify` |
| `ltx25` (`--no-256grf`) | Lossless | `338.837` | `VVAE=907.861 ms`, `AVAE=302.198 ms` (`p0=0, p1=4`) | `measured_phase2d2_ltx25_dit_and_vae_device_spans` |
| `ltx25` (`--256grf`) | Opt-In | `344.794` | `VVAE=913.307 ms`, `AVAE=306.281 ms` (`p0=0, p1=4`) | `measured_phase2d2_ltx25_dit_and_vae_device_spans` |
| `minimax_h3` (FP32 VAE) | Lossless | `20572.724` | `VVAE=38460.851 ms`, `AVAE=703.874 ms` (`p0=0, p1=4`) | `measured_phase2d2_minimax_h3_dit_and_vae_device_spans` |
| `minimax_h3` (`--vae-bf16`) | Opt-In | `20618.184` | `VVAE=15118.901 ms`, `AVAE=704.534 ms` (`p0=0, p1=4`) | `measured_phase2d2_minimax_h3_dit_and_vae_device_spans` |

*(Unchanged Wave-73C/Phase-2A baseline rows retained in `ikc-ledgers-phase2-v2.json`: `qwen4` `11.25/11.475`, `muse_glimmer` `47.025/34.774`, `gemma4` `23.394/21.188`, `qwen35` `62.685/47.103`, `lfm3` `30.576/30.898`; `nemochonk` waived `host_ram_unavailable_on_6card_lab`.)*

## Audits, Verification & Artifacts

- **Codex Astra 6.3 `xhigh -s read-only`:** `BLOCK 2/21/8` (R1) → `2/10/5` (R2) → `2/3/1` (R3) → `1/1/0` (R4) → `1/1/0` (R5) → `1/1/0` (R6) → **`VERDICT: PASS 0/0/0` (R7)**.
- **Key fixes validated:** Zero default `sycl::event()` / `B70_PROF=0` closure heap allocs; per-duet stack-local atomic sink + `H3IncSinkClearGuard` saving/restoring both TLS values (`7,168/7,168` modeled 3-pair + nested-throw cases); canonical `mem-watchdog.sh 2048` + integer KiB floor checks; whole-campaign fail-closed fault/journal rejection + durable resume abort (`save()` invariant, `38/38` resume refusals); strict per-run `mode`/`kv`/switches/hashes; `parse_prof_stderr` int counts; iterative deep-nesting checks (no `RecursionError`); blank Opt-In `quality_class` rejection.
- **Gates:** `env-check --strict-allowlist` & `--no-allowlist` `66/0/0/0/0`, 16 video headers `0`, `tools/ikc/lint_core.py` `0` errors, `test_ikc_phase2d_tooling.py` `59/59 OK`, `test_minimax_h3_cli_http.py` (`24/24`) + `test_ltx25_cli_http.py` (`30/30`) = `54/54 OK`, `test_mla_moe_prefill_scope.py` `PASS`, `check-doc-links.py` `506 docs / 0 new broken`.
- **Artifacts:**
  - `results/ikc-phase2d2-wave73d2-live.json` (`319,984 B`, SHA-256 `dee376f849da93c81baf0bff424e28230c3e18e72cf36aca2d665a183d1df473`)
  - `results/ikc-ledgers-phase2-v2.json` (`62,191 B`, SHA-256 `3a21306788d566b7621114e12e9cdb5e4d1e5ee390586e977032c4cc64b89034`)
  - `results/ikc-ledgers-phase2-v1.json` (frozen, byte-identical: `40,765 B`, SHA-256 `432a9667ba31ec204e2c3581ab7d0bfff1ca7ee0665ae9a0e0835def0b5f3d9a`)
- **Deferred (documented P2):** `P2-6` (two minor wide-Inkling stage labels), `P2-8` (MiniMax overlapping video-VAE tile card-time vs elapsed distinction).
