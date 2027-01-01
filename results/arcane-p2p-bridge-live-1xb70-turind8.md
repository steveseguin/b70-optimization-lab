# Arcane P2P bridge on one B70 with two live ninja-p2p peers

On 2027-01-01, **all six endpoint pairs** returned HTTP 200 and `ok=true` on both paths. The two peers ran on the same host. The bridge logs contained only metadata, but the ninja-p2p sidecars retained message content in their local archives until cleanup.

[Full JSON receipt](arcane-p2p-bridge-live-1xb70-turind8.json) · [Setup and privacy guidance](../docs/p2p-remote-inference.md)

## Run configuration

| Component | Observed configuration |
|---|---|
| Host | `steve-TURIND8-2L2T`, 1× Intel Arc Pro B70 at `0000:03:00.0` |
| Release | `arcane-v2.12-universal-bmg_g31-ubuntu2404-x86_64.tar.gz` |
| Release commit | `d502c7272d6becd2882fe5ecfbc081457f0dcccb` |
| `bin/arcane` SHA-256 | `2b5f617c154cc520025471d692ed1dbd584de324c8814cae9b8d2f770879f63b` |
| RUNPATH | `[$ORIGIN/../lib]` |
| Bridge commit | `c71cb55c6eac512c3478c4a6fcac7d376f3573ce` |
| Target | `Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |
| Draft | `dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf` |
| Settings | Default `spec=15`, `ctx=8192`, `kv=q8_0` (quantized), `mode=balanced` |
| Loopback ports | Direct `18230`, proxy `18231` |

Server load took **7.544 s**. VRAM usage was **16.054 GiB** and the two engine processes used **218.5 MiB** combined RSS. Peer discovery took **1.065 s**. The proxy listed one model.

The server started without `LD_LIBRARY_PATH` (`server_ld_library_path.present=false`). Both child engines had it set to the extracted bundle's `lib` directory, recorded as `<bundle>/lib`. This run cannot establish whether RUNPATH alone suffices for the children.

## Paired requests

TTFT, wall time and server decode rate show **direct / P2P**. Token counts matched within each pair. Δ wall is P2P minus direct. A dash means the server supplied no value.

| Request | Prompt / output tokens | TTFT (ms) | Wall (ms) | Δ wall (ms) | Decode (tok/s) |
|---|---:|---:|---:|---:|---:|
| GET `/v1/models` | — | 0.7 / 30.5 | 0.7 / 30.5 | +29.8 | — |
| POST sentinel `/v1/chat/completions` | 169 / 64 | 419.2 / 556.2 | 419.2 / 556.2 | +137.0 | 205.59 / 204.89 |
| POST 64 tokens `/v1/chat/completions` | 174 / 64 | 560.6 / 640.1 | 560.6 / 640.1 | +79.5 | 142.96 / 142.76 |
| POST sentinel SSE `/v1/chat/completions` | 169 / 64 | 326.8 / 673.3 | 326.9 / 673.4 | +346.5 | 205.39 / 204.96 |
| POST `/v1/messages` | 169 / 64 | 324.9 / 472.3 | 324.9 / 472.3 | +147.4 | — |
| POST `/v1/responses` | 169 / 64 | 325.1 / 676.2 | 325.1 / 676.2 | +351.1 | — |

For GET and non-streaming requests, TTFT measures time to the first body byte. For SSE it measures time to the first event with content or reasoning, falling back to the first data event. The proxy buffered the full SSE response before delivery.

This was a transport check. The harness recorded `response_contains_expected=false` on all ten generation requests. HTTP success establishes neither answer correctness nor token parity. A direct warmup preceded the pairs. The first two non-streaming chat pairs had 0 cached prompt tokens on the direct path and 169 and 174 respectively over P2P. Both SSE requests reused 169 tokens. The wall differences include polling, buffering and differences in server work. They cannot isolate network latency or establish a speed advantage.

## Privacy and cleanup

A fresh random room and password isolated the run from the production `ag_fleet_*` room, which remained untouched. The temporary directory and both state directories used mode `0700`. The environment file used `0600`. Neither credential value was saved in the receipt.

- **Bridge stdout/stderr** — All five lines in `provider.log` (470 B) and all five in `proxy.log` (495 B) contained only timestamped request metadata. Each had zero prompt sentinel, completion sentinel or password matches. This is the scope of `bridge_logs_clean=true`.
- **Sidecar state** — ninja-p2p archives consumed `dm` and `respond` envelopes under `<state-dir>/archive/`. The pre-cleanup scan included 22 state files alongside the two logs. It found both sentinels and the room name in state. The password was absent across the combined scan.

| Raw combined scan field | Value |
|---|---|
| `prompt_sentinel_absent_in_logs` | `false` |
| `completion_sentinel_absent_in_logs` | `false` |
| `password_absent_in_logs` | `true` |
| `room_name_appears_in_logs_or_state` | `true` |

The proxy, provider and server exited cleanly after SIGTERM. Both sidecars stopped successfully. The temporary directory was deleted immediately after the run, leaving zero orphans. Total process time was **14.651 s**. The journal fault delta was 0. The separate `dmesg_fault_delta` was unavailable and remains `null`.
