# Remote Inference Over ninja-p2p (Phase 1 Bridge)

Use a remote machine's Arcane GPU server through your own loopback address. Design background: [P2P Distributed Inference RFC](p2p-distributed-inference-rfc.md) (Phase 1 request routing).

## 1. Overview

`tools/arcane_p2p_bridge.py` bridges a local Arcane OpenAI/Anthropic-compatible HTTP server and the **ninja-p2p** WebRTC room network in one of two modes:

- **Provider (`--serve`):** polls your loopback Arcane server for health and models, advertises them to the room, and executes requests from admitted peers against your local server.
- **Client proxy (`--proxy`):** binds a local HTTP proxy on loopback and routes incoming requests to a pinned or auto-selected provider peer over ninja-p2p direct messages.

Transport rides outbound WebRTC sessions inside a shared ninja-p2p room, so there are **zero inbound firewall ports** to open and **zero public HTTP exposure**: both Arcane and the proxy listen on loopback only. Phase 1 routes complete requests to one peer — it does not split layers or KV cache across machines.

## 2. Prerequisites

- **Python 3.11+** — standard library only, zero `pip` packages.
- **Node.js + ninja-p2p with WebRTC** on both machines:
  ```bash
  npm install -g @vdoninja/ninja-p2p @roamhq/wrtc
  ninja-p2p doctor
  ```
- **Provider only:** Arcane running and bound to `127.0.0.1` (bridge default `http://127.0.0.1:8080`). Verify locally: `curl -fsS http://127.0.0.1:8080/health`.
- Both sides join the **same `NINJA_ROOM` with the same `NINJA_PASSWORD`**, each with a **unique `--id`**. The bridge gives each sidecar a separate temporary state directory by default.

## 3. Room Credentials Setup

Keep room secrets in a dotenv file outside version control. The bridge passes `NINJA_ROOM` and `NINJA_PASSWORD` to `ninja-p2p` **via child environment variables only, never on CLI argv** (where shell history and process listings expose them).

```bash
mkdir -p ./p2p-secrets && chmod 700 ./p2p-secrets
cat > ./p2p-secrets/room.env <<'EOF'
NINJA_ROOM=your-private-room-name
NINJA_PASSWORD=replace-with-long-random-passphrase
EOF
chmod 600 ./p2p-secrets/room.env
```

- Never commit credentials or pass `NINJA_PASSWORD=...` on the command line. `NINJA_ROOM` is required; always set `NINJA_PASSWORD` for an encrypted private room.
- The parser accepts plain `KEY=VALUE` (optional `export ` and quotes) and never executes shell syntax. Values already exported in your shell environment take precedence over the file.
- Group/world permission bits emit a warning; keep the directory at `700` and file at `600`.

## 4. Provider Quickstart

Run on the Arcane GPU host. **Fail closed:** `--serve` refuses to start unless you pass at least one `--allow-peer <id>` or explicitly opt into `--allow-any-room-peer`.

```bash
export ARCANE_API_KEY='local-arcane-bearer-token'   # only if local Arcane requires a token
python3 tools/arcane_p2p_bridge.py \
  --serve \
  --env-file ./p2p-secrets/room.env \
  --id provider-b70-1 \
  --arcane-url http://127.0.0.1:8080 \
  --allow-peer peer-stream-id-of-client-1 \
  --allow-peer peer-stream-id-of-client-2 \
  --api-token-env ARCANE_API_KEY \
  --gpu "Arc Pro B70" \
  --max-inflight 4 \
  --idle-refresh-s 15
```

- **`--allow-peer <id>` (repeatable):** allowlists caller identities matched against `streamId`/`peer_id` from `ninja-p2p peers --json` (unlisted callers get `403`).
- **`--allow-any-room-peer`:** disables the allowlist so any room member can submit jobs. Use only on fully trusted private rooms; prefer `--allow-peer`.
- **`--arcane-url`:** `http`/`https` origin on `127.0.0.1`, `localhost`, or `[::1]` with no path prefix, query, fragment, or userinfo. Default `http://127.0.0.1:8080`.
- **`--api-token-env VARNAME`:** names an env var in the provider's **shell environment** holding the local Arcane bearer token. It is sent only as `Authorization: Bearer ...` on the local loopback hop, removed from the `ninja-p2p` child environment, and never sent over P2P.
- **`--gpu`:** label advertised in work state (default `arcane-xpu`). See [state and archive settings](#state-and-archive-settings) for both bridge modes.
- **Limits:** `--max-body-bytes` (default 4 MiB), `--max-response-bytes` (default 8 MiB), `--max-frame-bytes` (default `48000`, range `1024`–`65535`).

## 5. Client Proxy Quickstart

Run on the client machine. Once the proxy starts, find provider IDs in the `data[].id` field of `GET /v1/p2p/peers`.

```bash
python3 tools/arcane_p2p_bridge.py \
  --proxy \
  --env-file ./p2p-secrets/room.env \
  --id client-laptop-1 \
  --listen 127.0.0.1:8081 \
  --peer auto \
  --model-filter your-model-id \
  --timeout-s 120 \
  --allow-peer provider-stream-id-1
```

- **`--listen`:** loopback-only bind (`127.0.0.1:8081` default; `[::1]:8081` and strictly loopback `localhost` allowed). Wildcard (`0.0.0.0`) and LAN addresses fail startup.
- **`--peer`:** `auto` (default) selects a compatible peer per request; a specific peer ID pins inference and `/v1/models` to that provider.
- **`--model-filter`:** restricts routing to peers advertising this model ID and fills in `model` when omitted from a request. Mismatched requested models are refused, never silently rerouted.
- **`--allow-peer` (proxy side):** optional client-side allowlist of provider IDs. With a fixed `--peer`, that ID must appear in `--allow-peer` if any are given.
- **`--timeout-s`:** per-request response timeout in seconds (default `120`).

Point tools at `http://127.0.0.1:8081` (`http://127.0.0.1:8081/v1` for OpenAI base URLs). Client `Authorization` headers are stripped, so SDKs accept any placeholder `api_key`:

```bash
curl http://127.0.0.1:8081/health
curl http://127.0.0.1:8081/v1/p2p/peers
curl http://127.0.0.1:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"your-model-id","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```
- OpenAI SDK: `OpenAI(base_url="http://127.0.0.1:8081/v1", api_key="unused")`
- Anthropic SDK: `Anthropic(base_url="http://127.0.0.1:8081", api_key="unused")`

## 6. Supported Endpoints & Routing

The proxy accepts six exact paths. Only the original five are eligible for forwarding.

| Path | Method | Behavior |
|---|---|---|
| `/health` | `GET` | Proxy: local proxy status + peer summary. Provider: forwarded to Arcane. |
| `/v1/p2p/peers` | `GET` | Local proxy only. Lists peer metadata without forwarding an inference request. |
| `/v1/models` | `GET` | `--peer auto`: merged models advertised by online peers. Fixed `--peer`: forwarded to that peer. |
| `/v1/chat/completions` | `POST` | Forwarded to Arcane (non-stream or `stream: true`). |
| `/v1/messages` | `POST` | Anthropic Messages API; forwarded to Arcane. |
| `/v1/responses` | `POST` | OpenAI Responses API; forwarded to Arcane. |

- **Deterministic `select_peer`:** keeps online, non-draining peers matching `--allow-peer`, `--model-filter`, and advertising the request's `model`. Ranks lexicographically by `(idle lane first, lowest EWMA latency / RTT, peer_id)`, so identical snapshots give identical routes.
- **Pre-first-byte failover:** under `--peer auto` (up to 4 ranked candidates), failover happens **only before anything started on the worker**: P2P send failure (`transport_error`), local upstream connection refused (`not_started`), or `503` capacity refusal. Fixed `--peer` tries only that peer. Once a real status (`200`/`400`/`401`/`404`/`500`) or body arrives, the proxy **never replays or splices** onto another peer.
- **SSE delivery:** `stream: true` responses are returned as `text/event-stream`, but Phase 1 buffers the provider's complete framed response before writing it to your HTTP client (not token-by-token live streaming across the hop).

### Inspect peers on the local proxy

`GET /v1/p2p/peers` reads the local ninja-p2p peer list and falls back to the proxy's filtered cache if the lookup fails. It skips the proxy itself and sorts rows by ID. A live lookup can include offline and unlisted peers. Listing a peer does not grant it access.

| Field | Type and meaning |
|---|---|
| `object`, `mode` | Strings. The object is `list` and the mode is `auto` or the pinned peer ID. |
| `peer_count`, `data` | Integer row count and array of peer objects. |
| `id`, `status`, `gpu`, `lane` | Strings identifying the peer and its advertised state. |
| `online`, `allowlisted` | Booleans. With no proxy allowlist, every peer is allowlisted. |
| `models` | Array of model ID strings after applying `--model-filter`. A row can have an empty array. |
| `ewma_rtt_ms` | Exponentially weighted average of completed request round trips in milliseconds, including provider work. Missing or non-finite values become `null`. |
| `last_seen_age_s` | Seconds since the last RTT update, or `null` without a sample. |

The response uses strict JSON. It omits raw peer records, room configuration, credentials and state directories. Use public labels for IDs, GPU names and models. The following HTTP 200 body came from Phase 1B discovery.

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

### Adaptive polling

Both bridges check the local inbox before starting a `ninja-p2p read` subprocess. A pending message triggers a read, and a nonempty batch triggers another immediate check. An empty inbox skips the read and waits **0.01 s** while requests are in flight or for two seconds after traffic, then **0.05 s** while idle. If the inbox is unavailable or its state is unknown, the bridge falls back to regular reads at the active interval. An empty read backs off, and the stop event interrupts polling waits.

## 7. Security & Privacy Guarantees

- **Transport encryption:** frames travel over ninja-p2p WebRTC DataChannels; credentials pass via environment only and `NODE_OPTIONS` is stripped from the child environment.
- **SSRF guard & literal-IP dialing:** `--arcane-url` and `--listen` must resolve strictly to loopback (`127.0.0.1` or `::1`); connections dial the **literal IP**. Wildcards, IPv4-mapped IPv6 tricks, userinfo, path prefixes, queries, and fragments are rejected.
- **3xx & encoding policy:** local HTTP calls never follow redirects — any `3xx` upstream status is rejected — and non-identity upstream `Content-Encoding` is rejected.
- **Exact path/method allowlist:** no query strings, `%` encoding, backslashes, `..`, double slashes, or trailing slashes. Only `content-type`, `x-request-id`, and `x-arcane-*` headers pass; `authorization`, `cookie`, and hop-by-hop headers are dropped.
- **Anti-spoofing & replay guard:** proxy responses must match an outstanding `req_id` **and** `sender == expected peer_id` (chunks reassemble per `(sender, req_id, chunk_id)`). Providers deduplicate `(sender, req_id)` in a bounded TTL cache and reject NaN/Infinity JSON.
- **Chunked `<48 KiB` framing:** large envelopes split into frames of at most `--max-frame-bytes` (default `48000` bytes, below 48 KiB and WebRTC's 64 KiB DataChannel limit) with TTL, chunk-count, and byte caps.
- **Bridge stdout and stderr** contain only allowlisted path (or `-`), status, byte count, latency, and error category. Local filesystem paths in errors are redacted and `ninja-p2p` stderr is omitted from bridge errors.

> **Honest privacy boundary:** WebRTC encryption protects data **in transit**, not from the endpoint running the model. Phase 1 provider peers receive your **plaintext prompts** and produce outputs locally and can retain or disclose them. **Only allowlist peers you trust.**

### State and archive settings

Both quickstarts use the defaults. The provider and the proxy each create a fresh **`0700`** directory under **`/dev/shm`** on Linux when that directory is writable and searchable. Otherwise they use the system temporary directory, which may be on disk. On normal shutdown the bridge removes the directory it created, even with `--no-zero-archive`.

- **`--state-dir DIR`** preserves the directory on stop. Use a dedicated private directory per peer. An empty argument is rejected. Archive cleanup still applies inside an explicit directory.
- **`--zero-archive` is on by default.** After each read attempt and on stop, the bridge removes regular `*.json` files directly under `<state-dir>/archive/`, including pre-existing ones. It skips symlinks, subdirectories and other file types. Cleanup is best effort. The sidecar can write messages before the purge, and a crash or filesystem error can leave files behind. Room names can remain in ninja-p2p metadata.
- **`--no-zero-archive`** disables the purge. Consumed `dm` and `respond` envelopes can contain plaintext prompts and completions. Keep each state directory private with `chmod 700`, prefer tmpfs and run `ninja-p2p prune-archive` regularly for each peer. Remove disposable state after shutdown.

## 8. Live 1x B70 E2E results

On 2027-01-01, two real ninja-p2p peers ran on the same host with Arcane v2.12 and Muse-Glimmer-1.5 30B INT4 Q4_K plus DFlash on one Intel Arc Pro B70 (`spec=15`, `ctx=8192`, quantized `kv=q8_0`, `mode=balanced`). Phase 1B loaded in 7.546 s with 16.054 GiB VRAM and 218.6 MiB engine RSS. Discovery took 1.066 s. Both phases returned **HTTP 200 and `ok=true` for all six pairs**.

Each value is P2P wall time minus direct wall time. Change is relative to the Phase 1A difference.

| Request | Phase 1A (`14990887b9`) | Phase 1B | Change |
|---|---:|---:|---:|
| GET `/v1/models` | +29.8 ms | +31.8 ms | +6.7% |
| `chat_sentinel_nonstream` | +137.0 ms | +67.1 ms | -51.0% |
| `chat_tok64_nonstream` | +79.5 ms | +59.4 ms | -25.3% |
| `chat_sentinel_sse` | +346.5 ms | +191.3 ms | -44.8% |
| `anthropic_messages` | +147.4 ms | +161.0 ms | +9.2% |
| `openai_responses` | +351.1 ms | +161.1 ms | -54.1% |

**Phase 1B passed 8/8 privacy checks.** The prompt sentinel, completion sentinel and password were absent from both the combined scan and the logs alone. Neither sentinel appeared in the archive. The scan found **zero archived JSON files** and seven state files, down from 22 state files in Phase 1A. Each log contained five metadata-only lines (`provider_1b.log`, 470 B and `proxy_1b.log`, 495 B). The room name remained in ninja-p2p metadata.

The runner probed peers again after sending SIGTERM to the proxy, so it received no HTTP status and measured no post-run RTT. Unit tests cover the RTT field. These single observations include a direct warmup, prompt cache hits, inference and SSE buffering. All generation requests failed the expected-text check. See the [paired measurements and privacy checks](../results/arcane-p2p-bridge-live-1xb70-turind8.md) for the limits of this transport test.

## 9. Troubleshooting

- **Startup error `provider mode requires --allow-peer ...`:** pass `--allow-peer <client-id>` (repeatable) or explicitly opt into `--allow-any-room-peer`.
- **Non-loopback URL rejected (`invalid configuration or bridge startup failure`):** use `--arcane-url http://127.0.0.1:PORT` (no `/v1` suffix) and `--listen 127.0.0.1:8081` (or `[::1]:8081`). Wildcards, LAN IPs, and off-box hostnames are refused.
- **Permission warning `env file has group/world permission bits set`:** run `chmod 600 ./p2p-secrets/room.env` and `chmod 700` on its directory. If `NINJA_ROOM` is missing from the file, export it in the shell.
- **Peer discovery wait / `503 no online allowlisted peer advertising the requested model`:** allow ~15–30 s after launch for room join and capability refresh (`--idle-refresh-s` default 15 s). Inspect `curl http://127.0.0.1:8081/health` for `online_peers`. Confirm matching room/password, distinct `--id`s, separate `--state-dir`s, and allowlists using the peer's actual `streamId` (`--peer`/`--allow-peer` and `--model-filter` must match advertised IDs). Run `ninja-p2p doctor` if WebRTC never connects.
- **`400` / `404` / `405` / `413`:** invalid JSON or framing, query/disallowed path, wrong method, or body larger than `--max-body-bytes` (4 MiB).
- **`403`:** peer not in provider `--allow-peer` (or fixed proxy `--peer` not in proxy `--allow-peer`).
- **`502`:** local Arcane unreachable on the provider (`not_started`), upstream failure/oversized body, or P2P send error (`transport_error`). Verify Arcane responds on loopback.
- **`503`:** no eligible online peer, provider at `--max-inflight` capacity, or proxy in-flight limit reached.
- **`504`:** no peer response within `--timeout-s` (default 120 s) or local upstream timeout (`deadline`). Raise `--timeout-s` for long runs; `deadline` timeouts do not trigger failover.
- **Offline tests (pure stdlib, fake transport, no GPU or ninja-p2p needed):** `python3 -m unittest tests.test_arcane_p2p_bridge`
