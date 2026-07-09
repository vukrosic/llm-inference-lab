#!/bin/bash
# v3 sweep: methods beyond fp8+cudagraph. Champion to beat = fp8-cudagraph-8k @ 58.16 (quick bench).
# New methods: bitsandbytes online 4-bit (no download), fp8 KV cache, context-length variants.
set +e
cd /root/inference-demo || exit 1
mkdir -p sweep
VENV=/venv/main/bin
MODEL="Qwen/Qwen3.5-4B"
LB=/root/inference-demo/sweep/LEADERBOARD3.txt
PROG=/root/inference-demo/sweep/progress3.txt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "FASTSWEEP3 START $(date -u)" > "$LB"
printf "%-22s | %-8s | %-8s | %-8s | %s\n" "config" "single" "med_TPOT" "med_TTFT" "notes" >> "$LB"
echo "-----------------------------------------------------------------" >> "$LB"
: > "$PROG"

gpukill() { for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do kill -9 "$p" 2>/dev/null; done; }
drain() {
  gpukill; pkill -9 -f "vllm serve" 2>/dev/null; pkill -9 -f "EngineCore" 2>/dev/null
  pkill -9 -f "vllm bench" 2>/dev/null; pkill -9 -f "spawn_main" 2>/dev/null
  for i in $(seq 1 60); do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
    [ -z "$u" ] && u=99999
    [ "$u" -lt 1500 ] && return 0
    gpukill; sleep 2
  done
  return 1
}
getnum() { grep -a "$2" "$1" | tail -1 | grep -oE '[0-9]+\.[0-9]+' | tail -1; }

BEST_SINGLE=58.16; BEST_NAME="fp8-cudagraph-8k"; BEST_ARGS="--quantization fp8"; BEST_MAXLEN=8192

launch_wait() {
  local args="$1"; local maxlen="$2"; local log="$3"
  setsid $VENV/vllm serve "$MODEL" $args --max-model-len "$maxlen" \
    --gpu-memory-utilization 0.92 --port 8000 > "$log" 2>&1 &
  local pid=$!
  for i in $(seq 1 240); do
    curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1 && { echo 1; return; }
    kill -0 $pid 2>/dev/null || break
    sleep 2
  done
  local why="no-health"
  if grep -qa "out of memory\|OutOfMemory\|CUDA out of memory\|Free memory on device" "$log"; then why="OOM"
  elif grep -qa "Unknown quant\|not supported\|Unsupported\|NotImplementedError\|No module named" "$log"; then why="unsupported"
  elif grep -qa "must match the size of tensor\|size mismatch\|RuntimeError" "$log"; then why="incompatible"
  elif grep -qa "ValueError\|assert" "$log"; then why="config-error"; fi
  echo "$why"
}

run_fast() {
  local name="$1"; local args="$2"; local maxlen="$3"
  local log="/root/inference-demo/sweep/${name}.serve.log"
  local sb="/root/inference-demo/sweep/${name}.single.log"
  echo "### $name START $(date -u)" >> "$PROG"
  drain || { printf "%-22s | %-8s | %-8s | %-8s | %s\n" "$name" "-" "-" "-" "drain-fail" >> "$LB"; return; }
  local h=$(launch_wait "$args" "$maxlen" "$log")
  if [ "$h" != "1" ]; then
    printf "%-22s | %-8s | %-8s | %-8s | %s\n" "$name" "-" "-" "-" "$h" >> "$LB"; return
  fi
  $VENV/vllm bench serve --model "$MODEL" --host 127.0.0.1 --port 8000 \
    --dataset-name random --num-prompts 5 --random-input-len 64 \
    --random-output-len 96 --max-concurrency 1 > "$sb" 2>&1
  local single=$(getnum "$sb" "Output token throughput")
  local tpot=$(getnum "$sb" "Median TPOT")
  local ttft=$(getnum "$sb" "Median TTFT")
  printf "%-22s | %-8s | %-8s | %-8s | %s\n" "$name" "${single:--}" "${tpot:--}" "${ttft:--}" "ok" >> "$LB"
  if [ -n "$single" ]; then
    awk "BEGIN{exit !($single > $BEST_SINGLE)}" && { BEST_SINGLE="$single"; BEST_NAME="$name"; BEST_ARGS="$args"; BEST_MAXLEN="$maxlen"; }
  fi
}

# ---- phase 1: new methods ----
run_fast "bnb4-cudagraph"   "--quantization bitsandbytes"                8192
run_fast "bnb4-eager"       "--quantization bitsandbytes --enforce-eager" 8192
run_fast "fp8-kvfp8-cg"     "--quantization fp8 --kv-cache-dtype fp8"    8192
run_fast "fp8-cudagraph-2k" "--quantization fp8"                         2048
run_fast "fp8-cudagraph-16k" "--quantization fp8"                        16384

echo "-----------------------------------------------------------------" >> "$LB"
echo "champion after v3: $BEST_NAME @ ${BEST_SINGLE} tok/s single" >> "$LB"

# ---- phase 2: full re-bench ONLY if a v3 config beat the fp8-graphs champion ----
if [ "$BEST_NAME" != "fp8-cudagraph-8k" ]; then
  drain
  h=$(launch_wait "$BEST_ARGS" "$BEST_MAXLEN" "/root/inference-demo/sweep/WINNER3.serve.log")
  if [ "$h" = "1" ]; then
    $VENV/vllm bench serve --model "$MODEL" --host 127.0.0.1 --port 8000 \
      --dataset-name random --num-prompts 20 --random-input-len 128 \
      --random-output-len 256 --max-concurrency 1 > /root/inference-demo/sweep/WINNER3.single.log 2>&1
    $VENV/vllm bench serve --model "$MODEL" --host 127.0.0.1 --port 8000 \
      --dataset-name random --num-prompts 160 --random-input-len 256 \
      --random-output-len 256 --max-concurrency 64 > /root/inference-demo/sweep/WINNER3.agg.log 2>&1
    ws=$(getnum /root/inference-demo/sweep/WINNER3.single.log "Output token throughput")
    wt=$(getnum /root/inference-demo/sweep/WINNER3.single.log "Median TPOT")
    wa=$(getnum /root/inference-demo/sweep/WINNER3.agg.log "Output token throughput")
    echo "NEW WINNER $BEST_NAME  args=[$BEST_ARGS] maxlen=$BEST_MAXLEN" >> "$LB"
    echo "NEW WINNER full: single=${ws} tok/s (TPOT ${wt}ms)  aggregate(conc64)=${wa} tok/s" >> "$LB"
  else
    echo "NEW WINNER $BEST_NAME phase2 relaunch failed: $h" >> "$LB"
  fi
  drain
else
  echo "no v3 config beat fp8-cudagraph-8k; champion unchanged" >> "$LB"
fi

echo "FASTSWEEP3 DONE $(date -u)" >> "$LB"
echo "ALLDONE" >> "$LB"
