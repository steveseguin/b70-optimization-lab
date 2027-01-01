# Arcane P2P bridge on one B70 with two live ninja-p2p peers

On 2027-01-01, **all six direct and P2P pairs returned HTTP 200 and `ok=true` in both phases**. Phase 1B left **zero archived JSON files** at the final scan. Observed wall overhead fell in four cases and rose for model discovery and Anthropic Messages.

[JSON receipt](arcane-p2p-bridge-live-1xb70-turind8.json) · [Setup and privacy guidance](../docs/p2p-remote-inference.md)

The JSON root contains Phase 1B (`results_1b.json`). The `baseline_phase_1a` object preserves the Phase 1A receipt (`results.json`, commit `14990887b9`). Each phase has its own 12 requests. The discovery and post-run probes are separate.

## Run configuration

| Component | Observed configuration |
|---|---|
| Host | `steve-TURIND8-2L2T`, 1× Intel Arc Pro B70 at `0000:03:00.0` |
| Release | `arcane-v2.12-universal-bmg_g31-ubuntu2404-x86_64.tar.gz` |
| Release commit | `d502c7272d6becd2882fe5ecfbc081457f0dcccb` |
| `bin/arcane` SHA-256 | `2b5f617c154cc520025471d692ed1dbd584de324c8814cae9b8d2f770879f63b` |
| RUNPATH | `[$ORIGIN/../lib]` |
| Phase 1A bridge source | `c71cb55c6eac512c3478c4a6fcac7d376f3573ce` |
| Phase 1B bridge | Working changes on `14990887b9`, before the empty `--state-dir` fix |
| Target | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |
| Draft | `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |
| Settings | Default `spec=15`, `ctx=8192`, `kv=q8_0` (quantized), `mode=balanced` |
| Loopback ports | Direct `18230`, proxy `18231` |

| Measurement | Phase 1A | Phase 1B |
|---|---:|---:|
| Server load | 7.544 s | 7.546 s |
| VRAM | 16.054 GiB | 16.054 GiB |
| Combined engine RSS | 218.5 MiB | 218.6 MiB |
| Peer discovery | 1.065 s | 1.066 s |
| Models returned | 1 | 1 |
| Total process time | 14.651 s | 14.382 s |

In both runs, the server started without `LD_LIBRARY_PATH`. Both child engines had it set to the extracted bundle's `lib` directory, recorded as `<bundle>/lib`. These runs cannot establish whether RUNPATH alone suffices for the children.

## Before and after

Wall overhead is the P2P wall time minus the direct wall time for each pair. The percentage compares that difference with the Phase 1A baseline.

| Request | Phase 1A (`14990887b9`) | Phase 1B | Change |
|---|---:|---:|---:|
| GET `/v1/models` | +29.8 ms | +31.8 ms | +6.7% |
| `chat_sentinel_nonstream` | +137.0 ms | +67.1 ms | -51.0% |
| `chat_tok64_nonstream` | +79.5 ms | +59.4 ms | -25.3% |
| `chat_sentinel_sse` | +346.5 ms | +191.3 ms | -44.8% |
| `anthropic_messages` | +147.4 ms | +161.0 ms | +9.2% |
| `openai_responses` | +351.1 ms | +161.1 ms | -54.1% |

## Paired requests

TTFT, wall time and server decode rate show **direct / P2P**. Token counts matched within each pair. A dash means the server supplied no value.

### Phase 1A

| Request | Prompt / output tokens | TTFT (ms) | Wall (ms) | Δ wall (ms) | Decode (tok/s) |
|---|---:|---:|---:|---:|---:|
| GET `/v1/models` | — | 0.7 / 30.5 | 0.7 / 30.5 | +29.8 | — |
| POST sentinel `/v1/chat/completions` | 169 / 64 | 419.2 / 556.2 | 419.2 / 556.2 | +137.0 | 205.59 / 204.89 |
| POST 64 tokens `/v1/chat/completions` | 174 / 64 | 560.6 / 640.1 | 560.6 / 640.1 | +79.5 | 142.96 / 142.76 |
| POST sentinel SSE `/v1/chat/completions` | 169 / 64 | 326.8 / 673.3 | 326.9 / 673.4 | +346.5 | 205.39 / 204.96 |
| POST `/v1/messages` | 169 / 64 | 324.9 / 472.3 | 324.9 / 472.3 | +147.4 | — |
| POST `/v1/responses` | 169 / 64 | 325.1 / 676.2 | 325.1 / 676.2 | +351.1 | — |

### Phase 1B

| Request | Prompt / output tokens | TTFT (ms) | Wall (ms) | Δ wall (ms) | Decode (tok/s) |
|---|---:|---:|---:|---:|---:|
| GET `/v1/models` | — | 0.8 / 32.6 | 0.8 / 32.6 | +31.8 | — |
| POST sentinel `/v1/chat/completions` | 169 / 64 | 419.3 / 486.4 | 419.3 / 486.4 | +67.1 | 205.38 / 205.40 |
| POST 64 tokens `/v1/chat/completions` | 174 / 64 | 559.9 / 619.3 | 559.9 / 619.3 | +59.4 | 142.72 / 142.80 |
| POST sentinel SSE `/v1/chat/completions` | 169 / 64 | 327.6 / 518.9 | 327.6 / 518.9 | +191.3 | 205.29 / 204.88 |
| POST `/v1/messages` | 169 / 64 | 328.2 / 489.2 | 328.2 / 489.2 | +161.0 | — |
| POST `/v1/responses` | 169 / 64 | 328.0 / 489.1 | 328.0 / 489.1 | +161.1 | — |

For GET and non-streaming requests, TTFT measures time to the first body byte. For SSE it measures time to the first event with content or reasoning, falling back to the first data event. The proxy buffered the complete SSE response before delivery.

**These runs checked transport.** Both recorded `response_contains_expected=false` for all ten generation requests per phase. HTTP success and matching counts do not establish answer correctness or token parity. Each run included a direct warmup. The two non-streaming chat pairs used zero cached prompt tokens directly and 169 and 174 respectively over P2P. Both SSE paths reused 169 tokens. Each case ran once per phase. The differences include server work, polling and buffering, so they cannot isolate network latency or establish a speedup.

## Phase 1B peer discovery

The local proxy returned HTTP 200 for `GET /v1/p2p/peers` at discovery. The recorded body was

```json
{
  "object": "list",
  "mode": "auto",
  "peer_count": 1,
  "data": [
    {
      "id": "prov-edc1b29fafa7",
      "online": true,
      "status": "idle",
      "models": [
        "muse-glimmer-1.5-30b-int4-q4_k"
      ],
      "ewma_rtt_ms": null,
      "gpu": "card2-b70-03:00.0",
      "lane": "idle",
      "allowlisted": true,
      "last_seen_age_s": null
    }
  ]
}
```

The runner issued the post-benchmark probe **after proxy SIGTERM**. It recorded `http_status: null` (Python `None`) and an empty body object. There is no live post-run RTT sample. The peer endpoint unit test verifies a finite `ewma_rtt_ms` and maps NaN and infinity to JSON `null`.

## Privacy and cleanup

Both runs used an isolated temporary room. The temporary directory and both state directories used mode `0700`, and the environment file used `0600`. Neither receipt stores the room name or password.

**Phase 1A** had metadata-only bridge logs (`provider.log`, 470 B and `proxy.log`, 495 B). The combined scan found both sentinels in ninja-p2p state, where the sidecars archived consumed `dm` and `respond` envelopes. The password was absent.

**Phase 1B** passed **8/8 absence checks** with zero-archive enabled. All five lines in each of `provider_1b.log` (470 B) and `proxy_1b.log` (495 B) contained only timestamped request metadata. The raw fields ending in `_in_logs` cover both logs **and state**. The narrower `_in_bridge_logs` fields cover just the two logs.

| Scan field | Phase 1A | Phase 1B |
|---|---:|---:|
| `prompt_sentinel_absent_in_logs` | `false` | `true` |
| `completion_sentinel_absent_in_logs` | `false` | `true` |
| `password_absent_in_logs` | `true` | `true` |
| `prompt_sentinel_absent_in_bridge_logs` | — | `true` |
| `completion_sentinel_absent_in_bridge_logs` | — | `true` |
| `password_absent_in_bridge_logs` | — | `true` |
| `prompt_sentinel_absent_in_archive` | — | `true` |
| `completion_sentinel_absent_in_archive` | — | `true` |
| `archive_json_files_count` | — | `0` |
| `room_name_appears_in_logs_or_state` | `true` | `true` |
| `state_files_scanned_count` | `22` | `7` |

A dash indicates a field the baseline scan did not record. The state file count fell from 22 to 7. The room name remained in ninja-p2p metadata in both runs. Zero archived JSON files at scan time does not rule out transient writes before the purge.

In both phases the proxy, provider and server exited cleanly after SIGTERM. Both sidecars stopped successfully, the runner removed the temporary directory and no orphans remained. The journal fault delta was 0. The separate `dmesg_fault_delta` was unavailable and remains `null`.
