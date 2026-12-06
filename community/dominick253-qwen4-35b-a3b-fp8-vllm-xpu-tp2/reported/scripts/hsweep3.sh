#!/usr/bin/env bash
# hsweep.sh ARMFILE  -- run each arm on :18001 (prod must be stopped: GPUs are exclusive).
# ARMFILE lines: tag|EXTRA_ENV|MTP|extra vllm args|CCL_ENV (empty = default ofi/tcp block)
# Base flags = launch-prod.sh (fp8 KV, SEQS 5, UTIL .98, MNBT 4096, 262144, indexer fp8, mm caps, offload connector)
# unless the arm sets NOPROD=1 in EXTRA_ENV-free form via tag suffix. Results -> hyper/summary.txt, raw -> hyper/<tag>.*
set -u
W=/home/dom/vllm-qwen4-xpu-20261205; H=$W/hyper; mkdir -p $H; cd $W
PROD_ARGS=(--attention-config.indexer_kv_dtype fp8
  --mm-processor-kwargs '{"images_kwargs":{"size":{"longest_edge":4194304,"shortest_edge":65536}},"videos_kwargs":{"size":{"longest_edge":8388608,"shortest_edge":4096}}}'
  --media-io-kwargs '{"video":{"num_frames":-1}}' --trust-request-mm-kwargs)
OFFLOAD=(--kv-transfer-config '{"kv_connector":"OffloadingConnector","kv_role":"kv_both","kv_connector_extra_config":{"cpu_bytes_to_use":17179869184,"blocks_per_chunk":1}}')
while IFS="|" read -r tag envs mtp extra cclenv; do
  [[ -z "$tag" || "$tag" == \#* ]] && continue
  docker stop -t 10 qwen4-vllm-test >/dev/null 2>&1; sleep 3
  off=("${OFFLOAD[@]}"); [[ "$extra" == *NOOFFLOAD* ]] && { off=(); extra=${extra//NOOFFLOAD/}; }
  eval "xa=($extra)"
  start=$(date +%s)
  (CCL_ENV="$cclenv" PORT=18001 NAME=qwen4-vllm-test KV=fp8 MTP=$mtp SEQS=5 UTIL=0.98 MNBT=4096 MAXLEN=262144 EXTRA_ENV="$envs" \
     nohup ./launch.sh "${PROD_ARGS[@]}" "${off[@]}" "${xa[@]}" > $H/$tag.out 2>&1 &)
  sleep 3
  if ! ./guard_wait.sh 18001 qwen4-vllm-test ${BOOT_LIMIT:-300} > $H/$tag.wait; then
    echo "$tag FAILED_START $(tail -1 $H/$tag.wait) | $(grep -E "Error|error" $H/$tag.out | tail -2 | cut -c1-300)" >> $H/summary.txt; continue; fi
  boot=$(( $(date +%s) - start ))
  pool=$(grep -E "KV cache size" $H/$tag.out | tail -1 | sed -E 's/.*size: //')
  # warmup (graph/JIT/autotune) then measure
  python3 $W/bench/decode_probe.py http://127.0.0.1:18001 1 64 1 >/dev/null 2>&1
  python3 $W/bench/decode_probe.py http://127.0.0.1:18001 4 64 1 >/dev/null 2>&1
  c1=$(python3 $W/bench/decode_probe.py http://127.0.0.1:18001 1 768 3 2>&1 | tee $H/$tag.c1.jsonl | python3 -c 'import sys,json;v=[json.loads(l)["mean_stream"] for l in sys.stdin if l.startswith("{")];print("c1 %s"%v)')
  c4=$(python3 $W/bench/decode_probe.py http://127.0.0.1:18001 4 768 2 2>&1 | tee $H/$tag.c4.jsonl | python3 -c 'import sys,json;r=[json.loads(l) for l in sys.stdin if l.startswith("{")];print("c4 agg %s per %s"%([x["agg_decode_sum"] for x in r],[x["mean_stream"] for x in r]))')
  acc=$(curl -s localhost:18001/metrics | awk '/^vllm:spec_decode_num_accepted_tokens_total/{a=$2}/^vllm:spec_decode_num_drafts_total/{d=$2}END{if(d>0)printf "acc_len %.2f",1+a/d}')
  rnd=$(docker run --rm --network host -v /home/dom/models/qwen4-35b-a3b-fp8:/model:ro --entrypoint vllm local/vllm-xpu-qwen4:b70-fork-e4d9901b \
    bench serve --backend openai-chat --endpoint /v1/chat/completions --base-url http://127.0.0.1:18001 --model Intel --tokenizer /model --trust-remote-code \
    --dataset-name random --random-input-len 1024 --random-output-len 256 --ignore-eos --num-prompts 8 --max-concurrency 1 --seed 42 2>&1 \
    | grep -E "Output token throughput" | awk '{print "rnd1024/256c1 "$NF}')
  echo "$tag mtp=$mtp env=[$envs] ccl=[$cclenv] extra=[$extra] | boot ${boot}s pool $pool | $c1 | $c4 | $acc | $rnd" | tee -a $H/summary.txt
done < "$1"
docker stop -t 10 qwen4-vllm-test >/dev/null 2>&1
echo "SWEEP_DONE $(date -u +%FT%TZ)" >> $H/summary.txt
