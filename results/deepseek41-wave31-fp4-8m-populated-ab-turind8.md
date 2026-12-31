# DeepSeek-V4.1 #668 Live Matched Populated 8.0M A/B (`--kv f16` `offload=1` vs `--kv fp4` `offload=0`, 6× B70 EP6)

- **Wave:** `b70-668-8m-f16-vs-fp4-live-turind8`
- **Host:** `steve-TURIND8-2L2T` (`6× Intel Arc Pro B70 32 GiB BMG-G31`, AMD EPYC 9015 8-core, `15 GiB` RAM, `36 GiB` swap)
- **Binary / Server:** `arcane/build/b70_engine` (`19b0c3d9031280b3f216110f92cd3acb1627f2f5bc2a5f3f386e09224f95344b`, source `dfe0b2a829`, base results `4cc693eb`), unmodified `arcane/serve/universal_server.py`
- **Operating Point:** `--cards 0,1,2,3,4,5 --slots 64 --ctx 131072 --mode balanced` (**`8.0M` agg KV**, `B70_PROF=0`, `B70_HOST_CACHE=0`)
- **Workload:** `16` identical concurrent held-out multi-part ops-log tasks (`4,581–4,593` prompt toks each, **`73,363` total simultaneously populated KV** across `16` distinct slots, `temperature=0`, `max_tokens=384`)
- **Verdict:** **`PASS` — `--kv fp4` is `4.64×` faster end-to-end (`5.51×` prefill, `3.22×` decode / `3.62×` peak `B=16`, `4.88×` lower `p50` latency) with `16/16 EOS` and `16/16` (`13/13`) rubric accuracy on both arms.**

## Headline Matched A/B Results

| Metric | Arm A: `--kv f16` (`offload=1`) | Arm B: `--kv fp4` (`offload=0`) | `fp4` vs `f16` |
|---|---|---|---|
| **Execution path / offload** | `mode=identity path=epn`, `offload=1` (`r5` `1894/2560` Tier-0, **`634` NVMe-streamed**) | `mode=per-block path=ep6`, `offload=0` (**`2560/2560` 100% GPU-resident**) | Zero offload! |
| **HTTP 200 / EOS `stop` / Rubric (`13/13`)** | `16/16` / `16/16` / **`16/16`** | `16/16` / `16/16` / **`16/16`** | **100% task parity** |
| **Prefill / Output tokens** | `73,363` / `3,692` (`195–332`/req) | `73,363` / `3,779` (`195–335`/req) | Identical prompts, 0 capped |
| **Burst wall time** | `184768.57 ms` (`184.77 s`) | **`39807.10 ms` (`39.81 s`)** | **`4.64×` faster** |
| **Aggregate prefill (`WC` engine ms)** | `526.02 tok/s` | **`2898.16 tok/s`** | **`5.51×` faster** |
| **Aggregate decode (`WN` engine ms)** | `81.94 tok/s` | **`264.06 tok/s`** | **`3.22×` faster** |
| **Peak `B=16` decode step** | `91.93 tok/s` (`174.04 ms`) | **`333.09 tok/s` (`48.03 ms`)** | **`3.62×` faster** |
| **Per-request latency `p50 / p95 / max`** | `177.63s / 183.61s / 184.76s` | **`36.42s / 39.10s / 39.80s`** | **`4.88×` / `4.7×` / `4.64×`** |
| **Resets / `@@ERR` / Orphans** | `0 / 0 / 0` | `0 / 0 / 0` | Clean |

## Live DRM `fdinfo` Per-Rank VRAM Residency (GiB)

| Rank | `f16` Ready | `f16` Peak/Post | `fp4` Ready | `fp4` Peak/Post | `fp4` − `f16` Ready |
|---|---|---|---|---|---|
| `r0` | 30.848 | 30.910 | 28.239 | 28.294 | `-2.609` |
| `r1` | 30.880 | 30.942 | 27.681 | 27.736 | `-3.199` |
| `r2` | 30.876 | 30.938 | 27.862 | 27.917 | `-3.014` |
| `r3` | 30.891 | 30.953 | 29.424 | 29.479 | `-1.467` |
| `r4` | 30.930 | 30.988 | 29.192 | 29.238 | `-1.738` |
| `r5` | 30.937 | 30.991 | 29.669 | 29.716 | `-1.268` |

## Parity Analysis (`f16` vs `fp4` Across All `16` Completed EOS Responses)

- **Rubric accuracy:** `f16` **`16/16` (`13/13` checks each)** vs `fp4` **`16/16` (`13/13` checks each)** — zero decoy leaks (`EVENT_FALSE_ALARM` ignored on all `32` responses), zero length truncations (`32/32 finish_reason=stop`).
- **Exact final 4-line summary text match (`content`):** **`16/16`**
- **Exact full raw token-ID sequence match (incl. reasoning + EOS=`1`):** **`1/16`** (common prefix tokens: min `4`, median `43.5`, max `230`; full raw ID arrays + SHA-256 recorded in JSON).
- **Honest root-cause note:** At `8.0M` agg (`64×128K`), `--kv f16` is forced onto `mode=identity path=epn` (`offload=1`, `634` streamed experts on `r5`), whereas `--kv fp4` runs `mode=per-block path=ep6` (`offload=0`, `100%` GPU-resident). Consequently, raw reasoning-token divergences reflect both **FP4 E2M1 KV quantization** and the **EP placement / offload path switch** — while final task correctness remains **`16/16` (`13/13`)** on both arms.

## Per-Request Latency, Output Lengths, Rubric & SHA-256 Parity

| Req ID | `pt` | `f16` `ct` / ms | `fp4` `ct` / ms | Speedup | Rubric (`f16`/`fp4`) | Final Text Exact | Common Prefix | `f16` SHA-12 | `fp4` SHA-12 |
|---|---|---|---|---|---|---|---|---|---|
| `r00_ops00` | `4590` | `243` / 178499 | `313` / 39100 | `4.57×` | `13/13` / `13/13` | `True` | `124` | `fdf691f963fc` | `4103f8c13378` |
| `r01_ops01` | `4585` | `200` / 173100 | `199` / 35185 | `4.92×` | `13/13` / `13/13` | `True` | `78` | `c8809e1cb526` | `633155974fa7` |
| `r02_ops02` | `4583` | `209` / 174454 | `205` / 35427 | `4.92×` | `13/13` / `13/13` | `True` | `97` | `d0768814959e` | `b8d5c440b095` |
| `r03_ops03` | `4581` | `195` / 172349 | `196` / 35087 | `4.91×` | `13/13` / `13/13` | `True` | `52` | `949b9a3c52bc` | `033f67addcb8` |
| `r04_ops04` | `4592` | `229` / 177726 | `335` / 39804 | `4.47×` | `13/13` / `13/13` | `True` | `7` | `fadf5dced9a8` | `c9d9bcde3bec` |
| `r05_ops05` | `4589` | `210` / 175098 | `219` / 36249 | `4.83×` | `13/13` / `13/13` | `True` | `83` | `b0d3981c3cb9` | `7d63ab003f8c` |
| `r06_ops06` | `4584` | `315` / 183610 | `206` / 35710 | `5.14×` | `13/13` / `13/13` | `True` | `4` | `b655a1f2a4b6` | `a8d553c00ae2` |
| `r07_ops07` | `4581` | `212` / 175849 | `245` / 37250 | `4.72×` | `13/13` / `13/13` | `True` | `35` | `fb4ca23c3b37` | `e164f2e5ebd2` |
| `r08_ops08` | `4593` | `224` / 177526 | `217` / 36292 | `4.89×` | `13/13` / `13/13` | `True` | `113` | `40e527e4655c` | `73a7638d18f7` |
| `r09_ops09` | `4585` | `229` / 178087 | `229` / 36769 | `4.84×` | `13/13` / `13/13` | `True` | `230` | `8759f8149dc9` | `8759f8149dc9` |
| `r10_ops10` | `4584` | `210` / 175979 | `222` / 36552 | `4.81×` | `13/13` / `13/13` | `True` | `4` | `4d5f8ba56565` | `32184f19c80e` |
| `r11_ops11` | `4581` | `239` / 178987 | `248` / 37482 | `4.78×` | `13/13` / `13/13` | `True` | `144` | `44fbab821c9d` | `9442fd9490e4` |
| `r12_ops12` | `4589` | `223` / 177817 | `254` / 37735 | `4.71×` | `13/13` / `13/13` | `True` | `9` | `f9ae7191f27c` | `8fdda41ffc6b` |
| `r13_ops13` | `4584` | `202` / 175257 | `297` / 38986 | `4.5×` | `13/13` / `13/13` | `True` | `14` | `2587c71661b3` | `5e10bfe1aaf4` |
| `r14_ops14` | `4581` | `220` / 177725 | `199` / 35755 | `4.97×` | `13/13` / `13/13` | `True` | `10` | `d292bbcc53c6` | `c2ac8caf2ca4` |
| `r15_ops15` | `4581` | `332` / 184764 | `195` / 35614 | `5.19×` | `13/13` / `13/13` | `True` | `8` | `9212c757a968` | `43a37b987620` |

## Hygiene & Verification

- **`journalctl -k --after-cursor`:** `PRE/POST DIFF=0` (baseline fault count `14`, cursor `s=6bd30a0fa64c403f890aac797e458158;i=7bd14d;b=b687bd06aa244071a66781c6ee32399a;m=16445069b4;t=663de5b91d68d;x=4c9f37bbb965b37e`)
- **`dmesg_fault_delta`:** `null` (restricted: `Operation not permitted`)
- **Orphan processes:** `0` (`b70_engine` / `universal_server.py`)
- **Local lab repo:** clean & untouched (`0` modified files); `0` engine/server edits; `0` C++ compiles
- **JSON validation:** strict RFC 8259 (`allow_nan=False`, no `NaN`/`Infinity`); `16/16` exact `(prompt_tokens, completion_tokens)` wire-tap reconciliation via `IN E0 [OPSxx]` and `WC need=1` on BOTH arms; zero absolute user/mount path substrings in `.json` and `.md`
