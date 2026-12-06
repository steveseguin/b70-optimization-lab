#!/usr/bin/env bash
# serve_arm.sh TAG MTP ARGSFILE [IMAGE] -- launch a prod-equivalent arm on :18001 and wait healthy (no bench)
W=/home/dom/vllm-qwen4-xpu-20261205; cd $W; tag=$1; mtp=$2; af=$3
PROD_ARGS=(--attention-config.indexer_kv_dtype fp8
  --mm-processor-kwargs '{"images_kwargs":{"size":{"longest_edge":4194304,"shortest_edge":65536}},"videos_kwargs":{"size":{"longest_edge":8388608,"shortest_edge":4096}}}'
  --media-io-kwargs '{"video":{"num_frames":-1}}' --trust-request-mm-kwargs
  --kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":17179869184,"blocks_per_chunk":1}}')
eval "xa=($(cat $af))"
docker stop -t 10 qwen4-vllm-test >/dev/null 2>&1; sleep 3
(IMAGE=${4:-local/vllm-xpu-qwen4:b70-fork-e4d9901b} CCL_ENV= PORT=18001 NAME=qwen4-vllm-test KV=fp8 MTP=$mtp SEQS=5 UTIL=0.98 MNBT=4096 MAXLEN=262144 \
  nohup ./launch.sh "${PROD_ARGS[@]}" "${xa[@]}" > hyper/$tag.out 2>&1 &)
sleep 3; ./guard_wait.sh 18001 qwen4-vllm-test 500 | tail -1
grep -E "KV cache size" hyper/$tag.out | tail -1 | sed -E 's/.*size: //'
