#!/usr/bin/env bash
# Qwen4-35B-A3B-FP8 on vLLM XPU (PR #71939 overlay), dual B70 TP2.
# Usage: PORT=18001 NAME=qwen4-vllm-test KV=auto MTP=3 SEQS=64 UTIL=0.92 ./launch.sh [extra vllm args]
set -Eeuo pipefail
# CCL_ENV (hyperopt 2026-12-06): replaces the default oneCCL transport env block when set
W=/home/dom/vllm-qwen4-xpu-20261205
IMAGE=${IMAGE:-local/vllm-xpu-qwen4:b70-fork-e4d9901b}
PORT=${PORT:-18001}; NAME=${NAME:-qwen4-vllm-test}
KV=${KV:-auto}; MTP=${MTP:-3}; SEQS=${SEQS:-64}; UTIL=${UTIL:-0.92}; MAXLEN=${MAXLEN:-262144}; MNBT=${MNBT:-8192}
ENGRAM=${ENGRAM:-'{"disk_offload": true}'}  # hyperopt 2026-12-06: overridable (prod: RAM table)
spec=(); if (( MTP > 0 )); then spec=(--speculative-config "{\"method\":\"mtp\",\"num_speculative_tokens\":${MTP}}"); fi
exec docker run --rm --name "$NAME" --hostname "$NAME" --privileged --network host --device /dev/dri \
  --shm-size 32g --ulimit memlock=-1:-1 --log-driver journald --log-opt tag="$NAME" \
  --mount type=bind,source=/home/dom/models/qwen4-35b-a3b-fp8,target=/model,readonly \
  --mount type=bind,source=$W/cache,target=/root/.cache \
  -e ZE_AFFINITY_MASK=0,1 -e VLLM_WORKER_MULTIPROC_METHOD=spawn -e VLLM_ALLOW_LONG_MAX_MODEL_LEN=1 \
  ${CCL_ENV:--e CCL_ATL_TRANSPORT=ofi -e FI_PROVIDER=tcp -e FI_TCP_IFACE=lo -e CCL_ZE_IPC_EXCHANGE=pidfd -e CCL_SEND=direct -e CCL_RECV=direct} \
  -e CCL_TOPO_P2P_ACCESS=${P2P:-0} -e CCL_LOCAL_RANK_ID_ENV=LOCAL_RANK \
  -e GLOO_SOCKET_IFNAME=lo -e VLLM_XPU_ISOLATE_RANK_DEVICES=1 \
  ${EXTRA_ENV:-} \
  "$IMAGE" \
  --model /model --served-model-name Intel --host 0.0.0.0 --port "$PORT" \
  --trust-remote-code --tensor-parallel-size 2 \
  --max-model-len "$MAXLEN" --max-num-seqs "$SEQS" --max-num-batched-tokens "$MNBT" \
  --gpu-memory-utilization "$UTIL" --kv-cache-dtype "$KV" \
  --enable-prefix-caching --enable-chunked-prefill \
  --engram-config "$ENGRAM" \
  --enable-auto-tool-choice --tool-call-parser qwen4 --reasoning-parser qwen4 \
  "${spec[@]}" "$@"
