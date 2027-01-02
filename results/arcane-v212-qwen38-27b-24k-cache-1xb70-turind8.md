# Arcane v2.12 · Qwen3.8-27B · 24K prefix reuse

Qwen reused 99.48% of T2 and 99.12% of T3. Both follow-ups had zero cached tokens in v2.11.

2027-01-01T18:10:18.560368+00:00 · steve-TURIND8-2L2T · 1× Intel Arc Pro B70 32 GiB · `0000:03:00.0`

- models: `Qwen3.8-27B-Q4_K_M.gguf` · `kv=q8_0` · `mode=balanced` · `B70_HOST_CACHE_MB=4096`
- playbook: no-change(existing cache and memory diagnostics, no new optimization rule)
- [v2.11 baseline](arcane-v211-desktop-presets-1xb70-turind8.json) at `61240e5b5c` (part1_qwen38_27b_hc4096) · [v2.12 receipt](arcane-v212-qwen38-27b-24k-cache-1xb70-turind8.json)

## Before vs after

| Metric | Before (v2.11) | After (v2.12) |
| --- | --- | --- |
| Load (s) | 9.53 | 10.29 |
| Ready VRAM (GiB) | 19.153 | 19.153 |
| Ready RSS (MiB) | 215.3 | 186.9 |
| T1 prompt tokens | 23661 | 23679 |
| T1 cached tokens | 0 | 0 |
| T1 cached (%) | 0.0 | 0.0 |
| T1 completion tokens | 41 | 41 |
| T1 TTFT (s) | 76.91051 | 77.7091 |
| T1 wall (s) | 79.28305 | 80.0302 |
| T1 decode (tok/s) | 17.27 | 17.67 |
| T1 engine RSS (MiB) | 1514.9 | 2405.5 |
| T2 prompt tokens | 23812 | 23799 |
| T2 cached tokens | 0 | 23675 |
| T2 cached (%) | 0.0 | 99.48 |
| T2 completion tokens | 170 | 164 |
| T2 TTFT (s) | 77.88808 | 1.3737 |
| T2 wall (s) | 87.53076 | 10.6789 |
| T2 decode (tok/s) | 17.63 | 17.62 |
| T2 engine RSS (MiB) | 3391.2 | 4158.0 |
| T1 TTFT / T2 TTFT (×) | 0.99 | 56.57 |
| T3 prompt tokens | 24091 | 24006 |
| T3 cached tokens | 0 | 23795 |
| T3 cached (%) | 0.0 | 99.12 |
| T3 completion tokens | 21 | 72 |
| T3 TTFT (s) | 81.10738 | 1.7967 |
| T3 wall (s) | 81.1643 | 5.8913 |
| T3 decode (tok/s) | — | 17.58 |
| T3 engine RSS (MiB) | 4203.8 | 4183.9 |
| T1 TTFT / T3 TTFT (×) | 0.95 | 43.25 |
| SIGTERM to exit (s) | 0.464 | 0.814 |

One slot, ctx=32768, HC=4096 MiB. The regenerated corpus was 65,403 characters. T1 had 18 more tokens than the baseline. The TTFT ratios compare each follow-up with T1 in its own run.

The v2.11 T2 AST check passed 24/24 vectors. T3 returned empty report_defect arguments and failed. v2.12 declared no tools and used a text follow-up for T3. Its content checks do not establish a tool fix or exact output parity.

The host cache log records 23,675 and 23,795 restored tokens, leaving 124 and 211 to evaluate. The prefix header was null. This warm-cache diagnostic uses compressed KV and cannot establish cold throughput.

The table converts the original v2.11 millisecond readings to seconds. The recorded baseline summary in the JSON rounds them to three decimal places. T3 had no measurable baseline decode span.

## API checks and shutdown

All three v2.12 turns passed HTTP and content checks. Anthropic Messages returned HTTP 200 with `end_turn` in 1.918 s. OpenAI Responses returned HTTP 200 with `completed` in 1.543 s and reused all 26 input tokens. Both generated 37 tokens.

SIGTERM returned exit code 0 without a forced kill. No orphans remained. Available memory reached a minimum of 8,576.2 MiB. Free swap stayed at 36,863.6 MiB.

## Release and environment

| Check | Verified value |
| --- | --- |
| release_commit | `d502c7272d6becd2882fe5ecfbc081457f0dcccb` |
| Tarball | `arcane-v2.12-universal-bmg_g31-ubuntu2404-x86_64.tar.gz` |
| Tarball SHA-256 | `9ae5d718db43b1794b8182b1e1537cabf2fc93870f3a6dfb84d8505cd9499795` |
| `bin/arcane` SHA-256 | `2b5f617c154cc520025471d692ed1dbd584de324c8814cae9b8d2f770879f63b` |
| RUNPATH | `[$ORIGIN/../lib]` |
| `env -i bin/arcane --version` | `Arcane v2.12-universal` |
| `env -i ldd bin/arcane` | `libsycl.so.9` resolved via `bin/../lib/libsycl.so.9`, zero `not found` and zero oneAPI entries |

Both direct checks ran without `LD_LIBRARY_PATH`. The v2.12 server ran as `python3 -I -B universal_server.py` under `env -i` with only `PATH`, `HOME`, `ZE_AFFINITY_MASK=0`, `B70_HOST_CACHE_MB=4096` and `B70_HOST_CACHE_STATS=1`. It received no `LD_LIBRARY_PATH`. The v2.11 server received `LD_LIBRARY_PATH=<PKG>/lib`.

universal_server.py:13560 prepends `<PKG>/lib` to LD_LIBRARY_PATH when spawning the engine child. The Qwen capture confirms LD_LIBRARY_PATH=`<PKG>/lib` in that child.

The kernel journal showed `journal_fault_delta=0`. There was no independent dmesg measurement (`dmesg_fault_delta: null`). Total process time was 113.38 s.
