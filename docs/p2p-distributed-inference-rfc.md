# RFC: Phased P2P Distributed Inference Over ninja-p2p & Hybrid Multi-GPU

Status: proposed; design only. No implementation, security, or performance claim is made here.

## 1. Executive Summary & Design Principles

This RFC adds distributed inference in three independently gated phases:
1. Route complete requests to an idle, compatible peer over a paired ninja-p2p WebRTC session.
2. Let explicitly enrolled peers volunteer capacity with honest trust tiers and resource limits.
3. Run contiguous-layer pipeline parallelism (PP) across trusted LAN nodes, composing discovery with
   the [hybrid backend proposal](hybrid-multi-vendor-rfc.md).

Phase 1 is request routing, not distributed execution. Phase 2 changes who may receive work, not what
cryptography protects. Phase 3 changes execution and inherits the hybrid RFC's numerical, KV-transaction,
backend-admission, and transport requirements. The objectives are capacity and utilization without
changing local behavior or disguising privacy costs.

Principles:
- **Local-first, opt-in only.** Without explicit configuration, advertisement, remote execution, volunteering, and network PP are disabled; local single-node behavior is unchanged.
- **Reuse ninja-p2p.** The design relies on discovery, pairing, NAT traversal, WebRTC sessions and mesh membership. Verify these capabilities against the deployed ninja-p2p version before enabling routing. Optional swarm transfers also require verified chunk support. The message names below are proposals for the inference protocol.
- **Separate contracts.** JSON control and binary activation frames are network protocols. `ArcBackendV1` remains a process-local C ABI; pointers and C++ types never cross a process or host.
- **Fail closed.** Exact model/weight identity, trust, context, VRAM reserves, and transport compatibility are admission requirements. Advertised capacity is only a hint.
- **No hidden quality change.** KV stays BF16/FP16. No compressed KV, silent activation downgrade, speculative shortcut, prompt/KV warming, or output-changing default is introduced.
- **Bounded operation.** Every queue, buffer, stream, and retry has a limit and terminal state.
- **Honest security.** WebRTC protects links, not endpoints. A plaintext worker can retain or disclose everything it receives despite transport encryption or a no-persistence policy.
- **Measure.** RTT, free VRAM, link rate, and operator estimates guide planning; correctness and measured end-to-end behavior decide acceptance.

Terminology: the **coordinator** owns the client request and route; a **worker** executes a complete
Phase 1/2 request; a **stage** owns a contiguous layer range in Phase 3. Stage zero owns embeddings and
the last owns final norm/head unless a separately validated plan says otherwise. A **route epoch** is a
coordinator-local capability/health snapshot; a **stage epoch** fences PP frames and KV state against
stale peers. A **session** is one authenticated WebRTC association between paired identities.

## 2. Phase 1 — Idle-GPU Request Routing via ninja-p2p

### 2.1 Capability and presence

After pairing, a peer may advertise ephemeral capabilities only to peers allowed to discover the lane:

```json
{
  "v": 1,
  "kind": "capability",
  "peer_id": "stable-paired-peer-identity",
  "epoch": 17,
  "models": [{
    "model_id": "publisher/model",
    "revision": "immutable-revision",
    "quant": "exact-quant-identity",
    "weight_digest": "sha256-of-canonical-manifest",
    "max_context": 32768,
    "kv_dtype": "bf16"
  }],
  "free_vram_bytes": 0,
  "reserved_vram_bytes": 0,
  "lane": "idle",
  "max_prompt_bytes": 1048576,
  "max_output_tokens": 4096,
  "expires_unix_ms": 0
}
```

`lane` is `idle`, `busy`, or `draining`; idle does not reserve capacity. Free VRAM is a fresh local
measurement, never aggregate pool VRAM. RTT is measured by health probes with monotonic local clocks,
not trusted from advertisements. Expired, malformed, duplicate-model, or inconsistent records invalidate
that peer's entry in the route epoch.

### 2.2 Deterministic routing, health, and failover

For each request, capture one route epoch and:
1. Filter by paired identity, trust tier, exact model/revision/quant/weight digest, KV dtype, context,
   request limits, idle state, unexpired presence, and healthy session.
2. Rank candidates lexicographically by integer `(estimated_cost_us, smoothed_rtt_us, peer_id)`. Cost
   estimates come from versioned local measurements; identical inputs therefore produce identical routes.
3. Ask the best candidate to reserve atomically. The worker recomputes weights + KV + scratch + transport
   + runtime reserve against usable VRAM and rejects insufficient capacity. Mark acceptance busy at once.
4. On explicit reservation refusal, try the next candidate from the same epoch. Send the prompt only
   after the worker reserves capacity. An unused reservation expires at its deadline.

Health uses bounded session liveness and `health.ping`/`health.pong` containing only nonce, sent time,
and capability epoch. A timeout marks a peer suspect; two consecutive failures or session loss marks it
unavailable. A successful probe plus fresh capability restores eligibility. Probes carry no prompt, output,
or KV state.

Failover increments `attempt` and retains `request_id`. Once the coordinator sends the request, only
an explicit terminal `not_started` from that worker before any delta permits failover. If acceptance
is uncertain after a failure or execution has begun on the failed worker, terminate the request
without replay or splicing. A client may submit a fresh request.

### 2.3 V1 request/response sketch

Control frames are bounded UTF-8 JSON. Credentials are session state, never JSON fields, URLs, capabilities,
or logs. Reject unknown major versions, oversized frames, invalid deadlines, and mismatched identities.
The examples use zero as a placeholder for expiry and deadline. Live messages must specify future timestamps.

```json
{
  "v": 1,
  "kind": "inference.request",
  "request_id": "random-128-bit-id",
  "route_epoch": 17,
  "attempt": 0,
  "model": {
    "model_id": "publisher/model",
    "revision": "immutable-revision",
    "quant": "exact-quant-identity",
    "weight_digest": "sha256-of-canonical-manifest",
    "kv_dtype": "bf16"
  },
  "input": { "prompt": "plaintext prompt" },
  "sampling": { "temperature": 0, "max_tokens": 128 },
  "limits": { "deadline_unix_ms": 0, "max_response_bytes": 1048576 },
  "stream": true
}
```

Streaming uses ordered `inference.delta` frames with `v`, `request_id`, `attempt`, `sequence` and `text`.
Number deltas consecutively from zero. The single terminal response carries the next `sequence`
and omits text already delivered. This example follows two deltas.

```json
{
  "v": 1,
  "kind": "inference.response",
  "request_id": "random-128-bit-id",
  "attempt": 0,
  "sequence": 2,
  "status": "ok",
  "finish": "stop",
  "usage": { "prompt_tokens": 4, "output_tokens": 2 },
  "error": null
}
```

Non-success statuses are `not_started`, `cancelled`, `deadline`, `capacity`, `model_mismatch`, `unauthenticated`,
`worker_failed`, and `invalid`; errors contain no sensitive bodies or backend dumps. The terminal sequence
closes the last delta. Missing, duplicate, or post-terminal deltas fail the stream. Non-streaming responses
carry the complete bounded output in `output.text`. There is no response cache or cross-request prompt/KV reuse.

### 2.4 Authentication and zero-persistence boundary

Require pairing that binds the authenticated peer identity to the WebRTC session. A short-lived
session token authorizes only named models, limits and a trust tier. Tokens expire, are compared in constant time, and are never advertised. Request ID + attempt +
authenticated peer is deduplicated in memory through the terminal deadline. Identity is not honest behavior.

**Zero prompt persistence** means prompts, outputs, deltas, activations, and KV are never intentionally
written to application logs, metrics, traces, swap files, or persistent caches; memory is reclaimed at
completion/cancellation. It is not forensic erasure: endpoint memory, crash dumps, swap, debuggers, and
malicious workers remain outside the guarantee and need separate deployment controls.

## 3. Phase 2 — Opt-In Volunteer Compute Pool & Honest Privacy / Split-Layer Boundaries

### 3.1 What peers can and cannot see

| Topology | Directly visible to an executing peer | Still exposed |
|---|---|---|
| Full-request routing | Plaintext prompt/output, timing, sizes, model identity | Endpoint retention/disclosure |
| PP stage zero | Prompt token IDs, generated IDs fed back for decode, embeddings, owned KV | Input and output recovery |
| PP intermediate stage (future) | Activations, positions, shapes, timing, owned KV | Activation/model inversion |
| PP last stage | Activations, logits, sampled/output tokens, owned KV | Output observation/inversion |
| Non-terminating relay | Ciphertext and traffic metadata if WebRTC is end-to-end | Traffic analysis |

WebRTC protects data in transit between authenticated endpoints. The coordinator, executing peers
and any relay that terminates the link can read and retain the plaintext they handle.

**Naive split-layer/pipeline execution over untrusted peers is not encrypted inference.** Treat embeddings and
intermediate activations as sensitive. They may reveal prompt content through inversion. The first
stage also sees generated token IDs fed back for decoding. The last stage sees logits and sampled tokens. Absence
of raw text from a frame must never be presented as confidentiality.

### 3.2 Opt-in trust tiers

- **Tier 0 — personal LAN/owned fleet (default):** one administrative domain; suitable for Phase 3 and private workloads subject to normal endpoint security.
- **Tier 1 — mutual-allowlist trusted peers:** named paired identities on both sides. Full-request and split execution still expose the data above; allowlisting expresses trust, not cryptography.
- **Tier 2 — public opt-in, non-sensitive workloads only:** explicit acknowledgement of endpoint visibility; no credentials, private documents, personal data, or sensitive prompts. No classifier is promised.

Every assignment records its tier. A lower-assurance peer cannot be promoted by latency, free VRAM, or
failover pressure, and Tier 2 never silently receives a Tier 0/1 job. TEEs, attestation, homomorphic or
encrypted inference, secure enclaves, and cryptographic activation protection are future research and
out of scope for Phase 2.

### 3.3 Admission, metering, cancellation, and peer leave

Volunteering requires owner-selected models, tier, schedule, concurrent lanes, prompt/output ceilings,
per-peer token/byte quotas, bandwidth rate, and a non-bypassable VRAM reserve. Local worker admission is
authoritative. Metering stores aggregate tokens, bytes, duration, and errors by peer, never bodies.
Quota excess rejects new work and cancels existing work only under the configured deadline policy.

Cancellation carries request ID, attempt, and deadline. Workers stop submission, drain in-flight work,
release request KV, and return `cancelled` or `deadline`. Graceful leave advertises `draining`, accepts
nothing new, and finishes or cancels existing work by deadline. Transport loss invalidates the attempt.
Phase 2 has no live migration or automatic continuation into another trust domain.

Model/stage artifacts may use ninja-p2p swarm chunk transfer only with bounded size/count, canonical
manifest digest, and artifact verification before admission. Transfer does not authorize execution,
establish provenance, or permit loading a peer-supplied backend plugin.

## 4. Phase 3 — LAN P2P Pipeline Parallelism + Hybrid Multi-GPU

### 4.1 Composition and ABI boundaries

Phase 3 combines Phase 1 identity/capability epochs and Phase 2 Tier 0/1 admission for two contiguous
stages on a trusted LAN. It extends the hybrid RFC’s initial PP2 plan across hosts.

- Each process uses Intel in-process or optional CUDA/HIP plugins through `ArcBackendV1` exactly as in the hybrid RFC. Fixed-width C data and opaque handles stay process-local; no STL, exception, SYCL object, vtable, device pointer, or event crosses hosts.
- A network stage proxy maps `ArcStageDesc`, KV transactions, and forwards to a separately versioned wire schema. `ArcKvPool` contents remain backend-local; aggregate VRAM is not globally addressable.
- All experts of an MoE layer remain on one stage. Cross-vendor TP and mid-layer expert routing are absent.
- Before weight upload, validate each stage against its own admitted backend, architecture, weight digest, kernel hash, IKC layout and KV profile. Both stages must agree on the model, split and wire format. Missing evidence or unsupported operators fail the whole plan.
- BF16/FP16 activation transport needs the hybrid RFC's exact-output admission. FP32 is the control format; a smaller wire type is never presumed lossless.

### 4.2 Activation framing and flow control

Phase 3 requires a reliable, ordered ninja-p2p stream. Each activation frame carries a fixed-width
little-endian header and tightly packed row-major `[rows, hidden]` payload. The header contains schema version, request ID, attempt, stage epoch,
source/destination stage, sequence, slot, position, rows, hidden, dtype, payload bytes, flags, and checksum.
Checksums detect corruption. WebRTC protects frame integrity in transit. A paired peer can still send
incorrect results. Reject stale epochs, gaps, duplicates, overflowed dimensions, invalid positions
and frames exceeding reserved buffers.

Start with at most two bounded buffers per direction. Reuse each buffer only after its last copy,
transport or compute operation completes. A local send does not establish remote completion.
Drain work on failure and quarantine buffers whose completion is uncertain.
Double buffering allows adjacent prefill chunks to overlap. Decode remains serial within a token.

`prepare_kv_append` must reserve at both stages before either commits. Advance the visible position
only after the final forward succeeds and both stages acknowledge the commit. Publish a checkpoint
only after both snapshots complete against one manifest binding prompt, model and weight digests,
split and position to each stage’s KV dtype, layout, ring state, byte length and checksum.

### 4.3 LAN serialization, RTT, and token budget

For the hybrid RFC's Muse example (`H = 6656`), one BF16/FP16 row is 13,312 bytes; `M=256` is 3.25 MiB
and `M=4096` is 52 MiB. These are ideal line-rate serialization floors, excluding protocol, copies,
headers, queueing, and acknowledgments:

| Link | Decode `M=1` | Prefill `M=256` | Prefill `M=4096` |
|---|---:|---:|---:|
| 1 GbE | 106.50 µs | 27.26 ms | 436.21 ms |
| 2.5 GbE | 42.60 µs | 10.91 ms | 174.48 ms |
| 10 GbE | 10.65 µs | 2.73 ms | 43.62 ms |
| 25 GbE | 4.26 µs | 1.09 ms | 17.45 ms |

For one boundary, `T = payload_bits / line_rate + one_way_latency + copy_and_queue_time`. Use RTT/2 as
one-way latency only for a symmetric measured path. Do not add full RTT to every one-way frame; add it
when a stop-and-wait round trip is actually on the critical path.

At 20 token/s, the budget is 50 ms/token. An assumed 30 ms WAN RTT contributes roughly 15 ms per one-way
boundary before compute, or 30 ms if waiting for a round trip. Serial PP boundaries multiply this cost;
WAN decode PP is therefore not a target. Even on LAN, fixed event/copy overhead can exceed decode payload
serialization.

Long prefill amortizes latency over large chunks and can overlap causal micro-chunks with stage compute.
Multi-node prefill and capacity-bound giant-model/MoE serving can be viable when whole layers fit with
reserves and measured transport is costed. This is a hypothesis, not a throughput promise; independent
replicas remain preferable when the model fits on one node.

### 4.4 Mid-generation peer drop

On timeout, leave, epoch mismatch, backend error, or sequence/checksum failure, stop frames, fence the old
stage epoch, cancel both stages and invalidate the affected request’s KV and entire distributed
checkpoint, including any locally committed half. Already emitted deltas
cannot be retracted; terminal `worker_failed` or `deadline` explicitly reports truncation. No half-committed
position or silent continuation is visible.

V1 fails the request after safe cleanup. Recovery from an independent, still-valid checkpoint
is future work requiring the hybrid snapshot gates, a new attempt, and matching model, layout,
position, and trust tier; it is not implicit failover.

## 5. Non-Goals, Threat Model Summary & Deterministic Verification Gates

### 5.1 Non-goals

- No custom DHT, WebRTC replacement, swarm protocol, anonymous routing, or public discovery hub.
- No confidentiality from malicious endpoints or claim that split activations are anonymized; Phase 2 excludes TEE/attestation deployment and encrypted computation.
- No cross-vendor TP, expert collectives, cross-host GPU pointers, RDMA requirement, or live migration. More than two PP stages waits for two-stage correctness evidence.
- No promised decode speedup, especially over WAN, or aggregate capacity without per-stage reserves.
- No compressed KV, output-changing defaults, resident public service, restart loop, token marketplace, payments, or reputation system presented as security.

### 5.2 Threat model summary

The design addresses accidental corruption, stale state, unauthenticated peers, simple replay, quota-bounded
resource exhaustion, and network observation where WebRTC is end-to-end. It cannot stop a paired worker
or stage from reading/retaining data, lying about capacity, returning wrong results, or performing model
or activation inversion. Peer IPs, timing, sizes, model identity, and availability remain metadata.
Deterministic recomputation may detect selected integrity failures but gives no confidentiality. Malicious
models/plugins need separate provenance and sandboxing; digest matching alone does not make code safe.

### 5.3 Pass/fail gates across two or more real peers

Every phase uses at least two independent ninja-p2p peer identities, fresh processes, fixed vectors, and recorded negative results. Loopback-only simulation or successful text generation is insufficient. Correctness gates precede speed observations.

**P1-G1 Discovery/routing:** With two compatible idle workers and incompatible peers, verify exact filtering, expiry, VRAM rejection, stable ties, atomic reservation, and repeated identical decisions per snapshot. Change one field at a time and require the preregistered route change. No opted-out peer may receive work.

**P1-G2 Envelope/auth/failover:** Test malformed/oversized frames, wrong digest, expired/replayed token, wrong peer, duplicate/missing deltas, cancellation, and consecutive health failures. Verify failover on reservation refusal or explicit `not_started`. Lost acceptance acknowledgments and mid-stream failures must never trigger replay or splicing. A canary prompt/output must be absent from persistent application logs, metrics, traces, and cache artifacts.

**P1-G3 Equivalence/concurrency:** Across two real workers, fixed greedy requests match each worker's direct local response exactly, including usage/finish state. Concurrent requests must not double-book an idle lane or expose another request's text/KV. Any speed observation needs at least two fresh runs and reports RTT, queueing, and failures with latency.

**P2-G1 Trust/quotas:** Tier 0/1 attempts from unallowlisted or Tier 2 identities, and Tier 2 reassignment after failure, must fail closed. Admit explicitly non-sensitive Tier 2 work only after acknowledgement with the inversion warning. Exhaust token, byte, concurrency, prompt-size, VRAM, and bandwidth limits separately; require deterministic rejection/cancellation and prompt-free aggregate metering.

**P2-G2 Leave/artifacts:** During queued, running, and streaming work, exercise graceful drain, cancellation, deadline, and abrupt session loss. A draining peer gets no new work and resources release within bounds. Reject swarm artifacts with bad chunk/manifest digest, size, count, or backend identity before execution.

**P3-G1 ABI/framing:** A C-only consumer validates process-local `ArcBackendV1`; network tests reject wrong schema, stale epoch, bad sequence/checksum, invalid dtype/range/position, oversized rows, and arithmetic overflow. Exercise `M=1`, `M=2`, `M=8`, `M=256`, and maximum supported chunk across two physical LAN peers. Prove buffer reuse awaits remote completion and no pointer/handle is serialized.

**P3-G2 Numerics/KV:** For every admitted split, compare FP32 boundary activations and final greedy tokens with the applicable whole-graph/layer-range oracle. Admit BF16/FP16 wire only under its exactness result. Test append-reservation failure at each stage, cancel after one-sided commit, reset/rewind, two slots, and checkpoint corruption. Require full 16-bit KV and no observable half-commit.

**P3-G3 Fault/capacity/performance:** Drop a peer during prefill transfer, between decode tokens, and before final commit; require fencing, explicit terminal failure, and complete cleanup. First demonstrate a model/context that fails single-node planning but fits every selected stage with reserves. Then run fresh interleaved measurements reporting activation size, serialization, RTT, copies, stage idle time, prefill/decode latency, and correctness together. Capacity success without speedup passes; warmed or hidden rerouting does not.

