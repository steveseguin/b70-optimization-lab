# Arcane v2.12 · Gemma 4 26B A4B · 12×4K capacity

Gemma completed 10/10 and 12/12 long requests at 4K context on one B70. Both groups had failed in v2.11.

2027-01-01T18:15:35.727765+00:00 · steve-TURIND8-2L2T · 1× Intel Arc Pro B70 32 GiB · `0000:03:00.0`

- models: `gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf` · `kv=q8_0` · `mode=balanced` · `B70_HOST_CACHE_MB=1024`
- playbook: no-change(existing cache and memory diagnostics, no new optimization rule)
- [v2.11 baseline](gemma4-26b-ssn-12x4k-baseline-turind8.json) at `16c464a43e` (arm1_12x1k, arm2_10x4k, arm3_12x4k) · [v2.12 receipt](arcane-v212-gemma4-26b-12x4k-1xb70-turind8.json)

## Before vs after

Before is v2.11 and after is v2.12. PT and CT are API prompt and completion tokens. TTFT measures time to first token. Output rates use total completions divided by wave wall time. A dash means unavailable.

| Wave | Pass | Errors | PT | CT | Wall (s) | Output tok/s | TTFT min (ms) | Median (ms) | Max (ms) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 12×1K cold Before | 12/12 | 0 | 9826 | 1536 | 13.417 | 114.49 | 4954.51 | 5742.28 | 6208.2 |
| 12×1K cold After | 12/12 | 0 | 9826 | 1536 | 13.576 | 113.14 | 4715.37 | 6166.15 | 6326.55 |
| 12×1K steady Before | 12/12 | 0 | 9826 | 1536 | 13.29 | 115.58 | 4825.98 | 5613.18 | 6082.62 |
| 12×1K steady After | 12/12 | 0 | 9826 | 1536 | 13.479 | 113.96 | 4620.73 | 6094.02 | 6204.59 |
| 10×4K cold Before | 0/10 | 10 | 0 | 0 | 17.497 | 0.0 | — | — | — |
| 10×4K cold After | 10/10 | 0 | 35028 | 1781 | 35.002 | 50.88 | 20810.87 | 23247.27 | 23768.85 |
| 12×4K cold Before | 0/12 | 12 | 0 | 0 | 14.174 | 0.0 | — | — | — |
| 12×4K cold After | 12/12 | 0 | 42092 | 2106 | 40.817 | 51.6 | 23904.78 | 27675.17 | 29080.77 |
| 12×4K short Before | — | — | — | — | — | — | — | — | — |
| 12×4K short After | 12/12 | 0 | 1146 | 134 | 0.991 | 135.19 | 545.78 | 754.06 | 755.52 |

Both v2.11 4K servers loaded, then every request returned HTTP 502 with “VMM device VRAM reserve exceeded” at 29.651 GiB. Failed requests reported zero API tokens and no first token. Their wall times measure time to failure.

The v2.11 server logs show 35,028 and 42,092 prompt tokens. The 12×4K list sums to 42,092, matching the stored sum and v2.12 usage. The baseline prose says 42,082 in error.

## Server load, VRAM and shutdown

| Slots × ctx | Load (s) | Ready (GiB) | Peak (GiB) | SIGTERM (s) |
| --- | --- | --- | --- | --- |
| 12×1K Before | 22.84 | 27.254 | 27.386 | 0.464 |
| 12×1K After | 27.65 | 27.254 | 27.383 | 0.264 |
| 10×4K Before | 22.44 | 26.162 | 29.651 | 0.264 |
| 10×4K After | 21.65 | 27.238 | 27.766 | 0.264 |
| 12×4K Before | 22.44 | 26.212 | 29.651 | 0.564 |
| 12×4K After | 22.04 | 27.484 | 28.090 | 0.214 |

Staged to a temporary NVMe file and deleted after the run. Free space on / was 98G. Temperature was 0.0. The 1K waves used 9 messages and a 128-token output limit. The long 4K waves used 43 messages and a 192-token limit.

P0-1 circular SWA and P0-2 WCB were on by default in d502c7272d without experimental flags or overrides. Both 4K logs confirm 1,280 ring rows per slot. VMM reservations fell from 4,400 to 400 MiB at 10 slots and from 5,280 to 480 MiB at 12 slots. These are virtual reservations. The fdinfo table reports measured VRAM.

WCB batches eligible prompt tails when the engine advertises support. The capture does not count WCB dispatches or isolate its effect. These compressed-KV request checks establish capacity and availability only. They do not test exact output parity.

Arm 4 ran inside the 12×4K server before shutdown. Its target was 64 tokens per prompt and the API recorded 95–98. The JSON preserves both copies of this single burst. There was no v2.11 counterpart.

All three v2.12 servers exited with code 0 on SIGTERM without forced kills or orphans. Available memory reached a minimum of 11,711.0 MiB. Free swap stayed at 36,863.6 MiB.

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

Both direct checks ran without `LD_LIBRARY_PATH`. The v2.12 server ran as `python3 -I -B universal_server.py` under `env -i` with only `PATH`, `HOME`, `ZE_AFFINITY_MASK=0`, `B70_HOST_CACHE_MB=1024` and `B70_HOST_CACHE_STATS=1`. It received no `LD_LIBRARY_PATH`. The v2.11 server received `LD_LIBRARY_PATH=<PKG>/lib`.

universal_server.py:13560 prepends `<PKG>/lib` to LD_LIBRARY_PATH when spawning the engine child. Gemma records ld_library_path=null on all three server launches. It did not capture the child environment independently. The Qwen capture confirms the child setting on the same release.

The kernel journal showed `journal_fault_delta=0`. There was no independent dmesg measurement (`dmesg_fault_delta: null`). Total process time was 184.36 s.

## v2.12 requests by slot

Every request reported zero cached tokens. Each wall time below belongs to one concurrent request.

### 12×1K cold

| Slot | PT | CT | TTFT (s) | Wall (s) | HTTP |
| --- | --- | --- | --- | --- | --- |
| 0 | 814 | 128 | 6.1673 | 13.4853 | 200 |
| 1 | 815 | 128 | 6.1673 | 13.4850 | 200 |
| 2 | 806 | 128 | 6.3266 | 13.5746 | 200 |
| 3 | 827 | 128 | 6.1664 | 13.4842 | 200 |
| 4 | 818 | 128 | 6.3262 | 13.5743 | 200 |
| 5 | 808 | 128 | 4.7158 | 13.1963 | 200 |
| 6 | 809 | 128 | 4.7158 | 13.1962 | 200 |
| 7 | 820 | 128 | 6.1659 | 13.4841 | 200 |
| 8 | 812 | 128 | 4.7154 | 13.1959 | 200 |
| 9 | 843 | 128 | 6.3252 | 13.5736 | 200 |
| 10 | 821 | 128 | 6.1656 | 13.4834 | 200 |
| 11 | 833 | 128 | 6.1653 | 13.4832 | 200 |

### 12×1K steady

| Slot | PT | CT | TTFT (s) | Wall (s) | HTTP |
| --- | --- | --- | --- | --- | --- |
| 0 | 814 | 128 | 5.4371 | 13.1816 | 200 |
| 1 | 815 | 128 | 6.0949 | 13.4143 | 200 |
| 2 | 806 | 128 | 4.6213 | 13.0646 | 200 |
| 3 | 827 | 128 | 6.2046 | 13.4773 | 200 |
| 4 | 818 | 128 | 6.0942 | 13.4136 | 200 |
| 5 | 808 | 128 | 4.6207 | 13.0643 | 200 |
| 6 | 809 | 128 | 6.0939 | 13.4134 | 200 |
| 7 | 820 | 128 | 6.2040 | 13.4769 | 200 |
| 8 | 812 | 128 | 6.0937 | 13.4130 | 200 |
| 9 | 843 | 128 | 6.0936 | 13.4128 | 200 |
| 10 | 821 | 128 | 6.2035 | 13.4763 | 200 |
| 11 | 833 | 128 | 6.2034 | 13.4764 | 200 |

### 10×4K cold

| Slot | PT | CT | TTFT (s) | Wall (s) | HTTP |
| --- | --- | --- | --- | --- | --- |
| 0 | 3502 | 179 | 21.7381 | 34.2064 | 200 |
| 1 | 3506 | 189 | 23.7689 | 35.0018 | 200 |
| 2 | 3460 | 192 | 20.8120 | 34.7097 | 200 |
| 3 | 3551 | 192 | 22.9046 | 34.9031 | 200 |
| 4 | 3507 | 192 | 22.9045 | 34.9030 | 200 |
| 5 | 3463 | 192 | 23.5900 | 34.9702 | 200 |
| 6 | 3465 | 165 | 23.5899 | 33.7145 | 200 |
| 7 | 3508 | 147 | 23.7678 | 32.8631 | 200 |
| 8 | 3468 | 156 | 20.8109 | 32.7989 | 200 |
| 9 | 3598 | 177 | 23.7675 | 34.5159 | 200 |

### 12×4K cold

| Slot | PT | CT | TTFT (s) | Wall (s) | HTTP |
| --- | --- | --- | --- | --- | --- |
| 0 | 3502 | 182 | 23.9063 | 39.7925 | 200 |
| 1 | 3506 | 192 | 25.9672 | 40.4771 | 200 |
| 2 | 3460 | 192 | 27.1353 | 40.5931 | 200 |
| 3 | 3551 | 192 | 27.1351 | 40.5927 | 200 |
| 4 | 3507 | 192 | 28.2153 | 40.6926 | 200 |
| 5 | 3463 | 175 | 28.2150 | 39.9995 | 200 |
| 6 | 3465 | 165 | 28.8830 | 39.6283 | 200 |
| 7 | 3508 | 192 | 28.9489 | 40.8156 | 200 |
| 8 | 3468 | 163 | 23.9048 | 38.6114 | 200 |
| 9 | 3598 | 155 | 29.0808 | 39.1917 | 200 |
| 10 | 3510 | 162 | 29.0806 | 39.6276 | 200 |
| 11 | 3554 | 144 | 25.0334 | 37.5308 | 200 |

### 12×4K short burst

| Slot | PT | CT | TTFT (s) | Wall (s) | HTTP |
| --- | --- | --- | --- | --- | --- |
| 0 | 95 | 11 | 0.7555 | 0.9793 | 200 |
| 1 | 95 | 11 | 0.5458 | 0.8221 | 200 |
| 2 | 95 | 11 | 0.7553 | 0.9786 | 200 |
| 3 | 95 | 11 | 0.7550 | 0.9786 | 200 |
| 4 | 95 | 12 | 0.7548 | 0.9902 | 200 |
| 5 | 95 | 11 | 0.7547 | 0.9782 | 200 |
| 6 | 95 | 11 | 0.7220 | 0.9478 | 200 |
| 7 | 95 | 11 | 0.7542 | 0.9779 | 200 |
| 8 | 95 | 12 | 0.7214 | 0.9776 | 200 |
| 9 | 95 | 11 | 0.7540 | 0.9776 | 200 |
| 10 | 98 | 11 | 0.7537 | 0.9772 | 200 |
| 11 | 98 | 11 | 0.7536 | 0.9776 | 200 |
