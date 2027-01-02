# Arcane v2.12 · MiniCPM-o 5.5 on one B70

**The model placed all four colors correctly in a fresh 1080p image.** A separate text turn on `/v1/realtime` completed and the WebSocket closed cleanly. All four towers loaded. This run did not test audio input, speech synthesis, or streaming video.

2027-01-01 22:42 UTC · `steve-TURIND8-2L2T` · Intel Arc Pro B70 32 GiB · card 0 · `0000:03:00.0` · [JSON receipt](arcane-v212-minicpmo-1xb70-turind8.json)

- models: `MiniCPM-o-5_5-Q4_K_M.gguf` with `--vision --audio --tts --token2wav`, one slot, `ctx=8192`, FP16 KV, balanced mode, native CPU tokenizer
- playbook: no-change(existing vision and WebSocket smoke checks, no new optimization or hardware limit)

## Fresh image · HTTP 200

`/v1/chat/completions` received one synthetic 1920×1080 PNG. Full detail produced **578 rows in 9 chunks**. The overview contributed 66 rows and the 8 detail slices contributed 64 rows each. The slice limit was 9. The image was uncached and the prompt had zero cached tokens.

| Measurement | Recorded value |
| --- | ---: |
| `vision_encode_ms` | 137.0 |
| Prompt / completion tokens | 650 / 42 |
| Client TTFT / wall (s) | 0.3764 / 0.7036 |
| Server `timings.ttft_ms` | 374.6429 |
| Server `timings.predicted_ms` | 321.7994 |
| Server `timings.predicted_per_second` (tok/s) | 130.5161 |
| Whole request (42 / 0.7036, tok/s) | 59.693007 |

The reply finished with `stop`. All four color names and positions match the image (`all_four_colors_mentioned=true`, `color_description_accurate=true`). The capture preserved this response.

```text
Based on the image provided:

*   **Top-left quadrant:** Red
*   **Top-right quadrant:** Blue
*   **Bottom-left quadrant:** Green
*   **Bottom-right quadrant:** Yellow
```

## Realtime · HTTP 101

The WebSocket client received **9 events**. The first event arrived at **22.89 ms** and the turn took **131.216 ms** in total. The first event was `session.created`. The capture provides no token counts or time to first text for this turn.

| Order | Event |
| --- | --- |
| 1–2 | `session.created`, `session.updated` (text only) |
| 3–4 | `conversation.item.created`, `response.created` |
| 5–6 | `response.text.delta` twice (25 and 4 characters) |
| 7 | `response.text.done` with `Hello, it's nice to meet you.` |
| 8–9 | `arcane.video_prompt`, `response.done` (`completed`) |

Both sides sent close frames (`clean_ws_close=true`). The client recorded `clean_tcp_eof_after_close=false`.

## Load, memory and shutdown

| Metric | v2.12 |
| --- | ---: |
| Load to ready | 32.013 s |
| Ready VRAM (xe fdinfo, `0000:03:00.0`) | 24735.68 MiB (24.156 GiB) |
| VRAM after checks (also the sampled peak) | 24995.688 MiB |
| Engine VmRSS at ready / after vision / after checks | 193.8 / 598.4 / 598.4 MiB |
| Engine VmRSS sampled peak | 612.0 MiB |
| SIGTERM to exit | 0.615 s |
| `total_process_elapsed_s` | 33.476 |

SIGTERM returned code 0 without a forced kill. The harness recorded `orphans_after_exit=0` and `journal_fault_delta=0`. Unprivileged access to dmesg was restricted, so the harness did not query it (`dmesg_fault_delta=null`).

The [v2.11 four-tower baseline](arcane-v211-minicpm-o55-4tower-realtime-turind8.json) loaded in 32.02 s with the same 24.156 GiB ready footprint on card 4. Its host cache was disabled. This run used 1024 MiB. The earlier WebSocket test timed cold and repeated frame processing under `exact_slice_cache`. Those timings cannot establish a speed change for this HTTP request.

## Linux release and loader checks

| Item | Verified value |
| --- | --- |
| Release commit | `d502c7272d6becd2882fe5ecfbc081457f0dcccb` |
| Archive | `arcane-v2.12-universal-bmg_g31-ubuntu2404-x86_64.tar.gz` |
| Archive SHA-256 | `9ae5d718db43b1794b8182b1e1537cabf2fc93870f3a6dfb84d8505cd9499795` |
| `bin/arcane` SHA-256 | `2b5f617c154cc520025471d692ed1dbd584de324c8814cae9b8d2f770879f63b` |
| RUNPATH | `[$ORIGIN/../lib]` |
| `env -i bin/arcane --version` | `Arcane v2.12-universal` |
| `ldd` | 0 missing, 0 oneAPI entries |

The direct binary check ran without `LD_LIBRARY_PATH`. The server started under `env -i` with `python3 -B` (without `-I`), `PATH`, `HOME`, `ZE_AFFINITY_MASK=0`, `B70_HOST_CACHE_MB=1024` and `B70_HOST_CACHE_STATS=1`. The process capture found **no `LD_LIBRARY_PATH` in server PID 87687** and **`LD_LIBRARY_PATH=<PKG>/lib` in engine PID 87688**. `<PKG>` denotes the extracted archive.
