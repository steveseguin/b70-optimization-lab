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
- Both sides join the **same `NINJA_ROOM` with the same `NINJA_PASSWORD`**, each with a **unique `--id`** and its **own `--state-dir`** so bridge state never collides with other ninja-p2p sidecars.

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
  --state-dir ./p2p-state/provider-b70-1 \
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
- **`--gpu`:** label advertised in work state (default `arcane-xpu`). **`--state-dir`:** isolated `0700` ninja-p2p state dir (defaults to a per-user, per-ID directory under the system temp dir).
- **Limits:** `--max-body-bytes` (default 4 MiB), `--max-response-bytes` (default 8 MiB), `--max-frame-bytes` (default `48000`, range `1024`–`65535`).

## 5. Client Proxy Quickstart

Run on the client machine. Find provider IDs via `curl http://127.0.0.1:8081/health` or `ninja-p2p peers --json` using the same `--state-dir`/`--id` (`peer_id` field).

```bash
python3 tools/arcane_p2p_bridge.py \
  --proxy \
  --env-file ./p2p-secrets/room.env \
  --id client-laptop-1 \
  --state-dir ./p2p-state/client-laptop-1 \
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
curl http://127.0.0.1:8081/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"your-model-id","messages":[{"role":"user","content":"Hello"}],"max_tokens":64}'
```
- OpenAI SDK: `OpenAI(base_url="http://127.0.0.1:8081/v1", api_key="unused")`
- Anthropic SDK: `Anthropic(base_url="http://127.0.0.1:8081", api_key="unused")`

## 6. Supported Endpoints & Routing

Only five exact paths with exact methods are accepted (anything else gets `404` or `405`):

| Path | Method | Behavior |
|---|---|---|
| `/health` | `GET` | Proxy: local proxy status + peer summary. Provider: forwarded to Arcane. |
| `/v1/models` | `GET` | `--peer auto`: merged models advertised by online peers. Fixed `--peer`: forwarded to that peer. |
| `/v1/chat/completions` | `POST` | Forwarded to Arcane (non-stream or `stream: true`). |
| `/v1/messages` | `POST` | Anthropic Messages API; forwarded to Arcane. |
| `/v1/responses` | `POST` | OpenAI Responses API; forwarded to Arcane. |

- **Deterministic `select_peer`:** keeps online, non-draining peers matching `--allow-peer`, `--model-filter`, and advertising the request's `model`. Ranks lexicographically by `(idle lane first, lowest EWMA latency / RTT, peer_id)`, so identical snapshots give identical routes.
- **Pre-first-byte failover:** under `--peer auto` (up to 4 ranked candidates), failover happens **only before anything started on the worker**: P2P send failure (`transport_error`), local upstream connection refused (`not_started`), or `503` capacity refusal. Fixed `--peer` tries only that peer. Once a real status (`200`/`400`/`401`/`404`/`500`) or body arrives, the proxy **never replays or splices** onto another peer.
- **SSE delivery:** `stream: true` responses are returned as `text/event-stream`, but Phase 1 buffers the provider's complete framed response before writing it to your HTTP client (not token-by-token live streaming across the hop).

## 7. Security & Privacy Guarantees

- **Transport encryption:** frames travel over ninja-p2p WebRTC DataChannels; credentials pass via environment only and `NODE_OPTIONS` is stripped from the child environment.
- **SSRF guard & literal-IP dialing:** `--arcane-url` and `--listen` must resolve strictly to loopback (`127.0.0.1` or `::1`); connections dial the **literal IP**. Wildcards, IPv4-mapped IPv6 tricks, userinfo, path prefixes, queries, and fragments are rejected.
- **3xx & encoding policy:** local HTTP calls never follow redirects — any `3xx` upstream status is rejected — and non-identity upstream `Content-Encoding` is rejected.
- **Exact path/method allowlist:** no query strings, `%` encoding, backslashes, `..`, double slashes, or trailing slashes. Only `content-type`, `x-request-id`, and `x-arcane-*` headers pass; `authorization`, `cookie`, and hop-by-hop headers are dropped.
- **Anti-spoofing & replay guard:** proxy responses must match an outstanding `req_id` **and** `sender == expected peer_id` (chunks reassemble per `(sender, req_id, chunk_id)`). Providers deduplicate `(sender, req_id)` in a bounded TTL cache and reject NaN/Infinity JSON.
- **Chunked `<48 KiB` framing:** large envelopes split into frames of at most `--max-frame-bytes` (default `48000` bytes, below 48 KiB and WebRTC's 64 KiB DataChannel limit) with TTL, chunk-count, and byte caps.
- **Bridge stdout and stderr** contain only allowlisted path (or `-`), status, byte count, latency, and error category. Local filesystem paths in errors are redacted and `ninja-p2p` stderr is omitted from bridge errors.

> **Honest privacy boundary:** WebRTC encryption protects data **in transit**, not from the endpoint running the model. Phase 1 provider peers receive your **plaintext prompts** and produce outputs locally and can retain or disclose them. **Only allowlist peers you trust.**

> **Local archives can contain prompts and completions.** The ninja-p2p CLI sidecar writes consumed `dm` and `respond` envelopes to `<state-dir>/archive/` on disk. In the live run, neither bridge log contained either sentinel or the password. The combined scan of those logs and 22 state files found both sentinels and the room name, but no password.
>
> Give each peer a dedicated `--state-dir` on tmpfs, set `chmod 700` on each directory and run `ninja-p2p prune-archive` periodically for each peer. Remove disposable state after stopping the sidecars. The relative state paths in the quickstarts may use persistent storage.

## 8. Live 1x B70 E2E results

On 2027-01-01, two real ninja-p2p peers ran on loopback with Arcane v2.12 and Muse-Glimmer-1.5 30B INT4 Q4_K plus DFlash on one Intel Arc Pro B70 (`spec=15`, `ctx=8192`, `kv=q8_0`, `mode=balanced`). Server load took 7.544 s, with 16.054 GiB VRAM and 218.5 MiB engine RSS. Peer discovery took 1.065 s. **All 6/6 pairs returned HTTP 200 and `ok=true` on both paths.**

TTFT, wall time and server decode rate show **direct / P2P**. Token counts matched within each pair. Δ wall is P2P minus direct. A dash means the server supplied no value.

| Request | Prompt / output tokens | TTFT (ms) | Wall (ms) | Δ wall (ms) | Decode (tok/s) |
|---|---:|---:|---:|---:|---:|
| GET `/v1/models` | — | 0.7 / 30.5 | 0.7 / 30.5 | +29.8 | — |
| POST sentinel `/v1/chat/completions` | 169 / 64 | 419.2 / 556.2 | 419.2 / 556.2 | +137.0 | 205.59 / 204.89 |
| POST 64 tokens `/v1/chat/completions` | 174 / 64 | 560.6 / 640.1 | 560.6 / 640.1 | +79.5 | 142.96 / 142.76 |
| POST sentinel SSE `/v1/chat/completions` | 169 / 64 | 326.8 / 673.3 | 326.9 / 673.4 | +346.5 | 205.39 / 204.96 |
| POST `/v1/messages` | 169 / 64 | 324.9 / 472.3 | 324.9 / 472.3 | +147.4 | — |
| POST `/v1/responses` | 169 / 64 | 325.1 / 676.2 | 325.1 / 676.2 | +351.1 | — |

The polling bridge added **about 30–351 ms** of observed wall time on loopback. These differences include server work and buffering as well as polling. TTFT measures the first body byte for ordinary responses and the first content or reasoning event for SSE (falling back to the first data event). The proxy buffers SSE until the response is complete.

This run checked transport. It included a direct warmup and prompt cache hits, and the expected text check was false for all generation requests. See the [live receipt and privacy findings](../results/arcane-p2p-bridge-live-1xb70-turind8.md) for the limits of the comparison.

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
