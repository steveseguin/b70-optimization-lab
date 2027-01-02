# Arcane v2.12 on one B70 · Gemma 4 P0-3 and Qwen4

On 1 January 2027 UTC, **29/29 Gemma requests and 3/3 Qwen turns returned HTTP 200** on Linux, host `steve-TURIND8-2L2T`, card 0 (Intel Arc Pro B70, 32 GiB, `0000:03:00.0`). Gemma recovered both needles after the sliding window wrapped. **SKIPPED** `--vision --slots 2` because the host lacked a Gemma-4-26B mmproj. The only available projector in cold storage was for 12B and risked a dimension mismatch.

Both models used balanced mode and **compressed Q8_0 KV**. These are release diagnostics. HTTP success measures request completion. Only the needle test explicitly checked both expected strings. The [JSON receipt](arcane-v212-p03-mtp-vision-qwen4-1xb70-turind8.json) includes the request arrays, log evidence and source hashes.

## Gemma 4 with MTP

The target was `gemma-4-26B-A4B-it-UD-Q8_K_XL.gguf` with `gemma-4-26B-A4B-it-Q4_0-MTP.gguf` (307 MB, `--spec 4`). Both arms logged a 1,024-token sliding window and 1,280 ring rows per slot. All requests reported zero cached tokens.

| Arm and workload | OK | Prompt tokens | Output tokens | Wall (s) | Median time to first token (ms) | Output tok/s |
|---|---:|---:|---:|---:|---:|---:|
| 1 × 4K · serial decode | 3/3 | 115 | 384 | 3.3603 | 86.69 | 114.27 |
| 1 × 4K · wrapped recall | 1/1 | 3,162 | 31 | 2.0218 | 1,830.18 | 15.33 |
| 12 × 4K · WCB short burst | 12/12 | 1,242 | 136 | 1.1739 | 949.41 | 115.86 |
| 12 × 4K · serial slot 0 | 1/1 | 34 | 128 | 1.3014 | 100.11 | 98.35 |
| 12 × 4K · FULL-4K | 12/12 | 41,024 | 1,536 | 34.2890 | 25,035.67 | 44.80 |

Output rates use the whole group wall time, including prefill. The table preserves the recorded rates. Recomputing from rounded wall times can change the last digit.

**Single slot.** Prose, code and math sustained 104.42, 137.80 and 157.92 tok/s during decode (mean 133.38). The 3,162-token prompt crossed three 1,024-token windows. The reply returned both `AMBER-FALCON-7421` and `COBALT-OTTER-9183`. MTP accepted 24 of 28 draft tokens on that request.

**Twelve slots.** The short burst used 103–106 prompt tokens per request. First tokens arrived between 728.36 and 950.63 ms. The separate serial slot-0 request sustained 105.73 tok/s during decode and accepted 84 of 172 draft tokens. The concurrent waves had the draft loaded. The logs establish MTP acceptance only for the serial request on this server. FULL-4K refers to the 4,096-token slot capacity. Actual prompts ranged from 3,371 to 3,509 tokens, each with 128 output tokens.

## Qwen4 decode and prefix reuse

`Qwen4-35B-A3B-XeBit4` used DBlaze-V4 (`--dflash-spec 7`), one 8,192-token slot and a 1,024 MiB host cache. All three streams finished with `stop`. The engine's emitted counts matched the HTTP completion counts on every turn.

| Turn | Prompt / output | Restored tokens | First token (ms) | Wall (s) | Client decode tok/s | Accepted / drafted |
|---|---:|---:|---:|---:|---:|---:|
| T1 cold | 5,205 / 41 | 0 | 767.9 | 0.9591 | 209.29 | 28 / 80 |
| T2 warm | 5,304 / 36 | 5,246 (98.91%) | 115.8 | 0.2012 | 410.14 | 30 / 42 |
| T3 warm | 5,368 / 34 | 5,340 (99.48%) | 104.5 | 0.1972 | 356.24 | 28 / 42 |

T2 and T3 evaluated only 58 and 28 new prompt tokens. The recorded cold-to-warm first-token ratios were 6.631× and 7.348× across different turns. T3 recalled T1's defect code and function name. This parity check covers request behavior and counts. The inputs contain no paired token oracle for exact decode parity.

## Release and launch environment

| Item | Verified value |
|---|---|
| Release commit | `d502c7272d6becd2882fe5ecfbc081457f0dcccb` |
| Archive | `arcane-v2.12-universal-bmg_g31-ubuntu2404-x86_64.tar.gz` |
| Archive SHA-256 | `9ae5d718db43b1794b8182b1e1537cabf2fc93870f3a6dfb84d8505cd9499795` |
| `bin/arcane` SHA-256 | `2b5f617c154cc520025471d692ed1dbd584de324c8814cae9b8d2f770879f63b` |
| RUNPATH | `[$ORIGIN/../lib]` |

The direct `env -i <PKG>/bin/arcane --version` check returned `Arcane v2.12-universal` with `LD_LIBRARY_PATH` unset. `ldd` showed zero missing libraries and zero oneAPI matches.

`universal_server.py` ran under `env -i` with only `PATH`, `HOME`, `ZE_AFFINITY_MASK=0`, `B70_HOST_CACHE_MB=1024` and `B70_HOST_CACHE_STATS=1`. The server received no `LD_LIBRARY_PATH`. Its `_prepend_bundled_lib_dir` helper set **`LD_LIBRARY_PATH=<PKG>/lib` for the child engine**, as observed in all three launches.

## Shutdown and storage

| Launch | Load (s) | Observed VRAM (GiB) | SIGTERM to exit (s) |
|---|---:|---:|---:|
| Gemma 1 × 4K | 21.65 | 26.523 peak | 0.714 |
| Gemma 12 × 4K | 22.04 | 28.380 peak | 0.514 |
| Qwen4 | 14.02 | 20.823 during turns | 0.564 |

All three servers exited with code 0 and left zero orphans. Both runs reported `journal_fault_delta=0` and `dmesg_fault_delta=null`. Total process times were 95.55 s for both Gemma arms together and 17.99 s for Qwen4. The temporary Gemma NVMe copy was deleted after the run, leaving 98G free on `/`.

models: Gemma-4-26B-A4B-it UD-Q8_K_XL + Q4_0-MTP, Qwen4-35B-A3B-XeBit4 + DBlaze-V4

playbook: no-change(release checks only, no new optimization or hardware limit)
