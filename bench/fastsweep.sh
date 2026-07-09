#!/bin/bash
# FAST single-stream exploration sweep + leaderboard. v2
# Fixes vs v1: drain() kills by GPU PID (nvidia-smi), health wait 480s,
# added bf16-cudagraph-4k config, launch uses absolute paths only.
set +e
cd /root/inference-demo || exit 1
mkdir -p sweep
VENV=/venv/main/bin
MODEL="Qwen/Qwen3.5-4B"
LB=/root/inference-demo/sweep/LEADERBOARD.txt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "FASTSWEEP v2 START $(date -u)" > "$LB"
printf "%-22s | %-8s | %-8s | %-8s | %s\n" "config" "single" "med_TPOT" "med_TTFT" "notes" >> "$LB"
echo "-----------------------------------------------------------------" >> "$LB"

gpukill() {
  for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); do
    kill -9 "$p" 2>/dev/null
  done
}

drain() {
  gpukill
  pkill -9 -f "vllm serve" 2>/dev/null
  pkill -9 -f "EngineCore" 2>/dev/null
  pkill -9 -f "vllm bench" 2>/dev/null
  pkill -9 -f "spawn_main" 2>/dev/null
  for i in $(seq 1 60); do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
    [ -z "$u" ] && u=99999
    if [ "$u" -lt 1500 ]; then return 0; fi
    gpukill
    sleep 2
  done
  return 1
}
getnum() { grep -a "$2" "$1" | tail -1 | grep -oE '[0-9]+\.[0-9]+' | tail -1; }

BEST_SINGLE=0; BEST_NAME=""; BEST_ARGS=""; BEST_MAXLEN=""

launch_wait() {   # args: extra maxlen logfile -> echoes 1 on health, else fail reason
  local args="$1"; local maxlen="$2"; local log="$3"
  setsid $VENV/vllm serve "$MODEL" $args --max-model-len "$maxlen" \
    --gpu-memory-utilization 0.92 --port 8000 > "$log" 2>&1 &
  local pid=$!
  for i in $(seq 1 240); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then echo 1; return; fi
    if ! kill -0 $pid 2>/dev/null; then break; fi
    sleep 2
  done
  # label order matters: OOM wins. vLLM's OOM is itself a ValueError and its
  # traceback contains 'assert', so check OOM FIRST and stop — otherwise a real
  # out-of-memory gets mislabeled "unsupported" (the v2 bug, seen on bf16-cudagraph-4k).
  local why="no-health"
  if grep -qa "out of memory\|OutOfMemory\|CUDA out of memory\|Free memory on device" "$log"; then
    why="OOM"
  elif grep -qa "Unknown quant\|not supported\|Unsupported\|NotImplementedError" "$log"; then
    why="unsupported"
  elif grep -qa "must match the size of tensor\|size mismatch\|RuntimeError" "$log"; then
    why="incompatible"
  elif grep -qa "ValueError\|assert" "$log"; then
    why="config-error"
  fi
  echo "$why"
}

run_fast() {   # name args maxlen
  local name="$1"; local args="$2"; local maxlen="$3"
  local log="/root/inference-demo/sweep/${name}.serve.log"
  local sb="/root/inference-demo/sweep/${name}.single.log"
  echo "### $name START $(date -u)" >> /root/inference-demo/sweep/progress.txt
  drain || { printf "%-22s | %-8s | %-8s | %-8s | %s\n" "$name" "-" "-" "-" "drain-fail" >> "$LB"; return; }
  local h=$(launch_wait "$args" "$maxlen" "$log")
  if [ "$h" != "1" ]; then
    printf "%-22s | %-8s | %-8s | %-8s | %s\n" "$name" "-" "-" "-" "$h" >> "$LB"
    return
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

# ---- phase 1: fast single-stream exploration (5 configs) ----
run_fast "bf16-eager-8k"     "--enforce-eager"                    8192
run_fast "fp8-eager-8k"      "--quantization fp8 --enforce-eager" 8192
run_fast "fp8-cudagraph-8k"  "--quantization fp8"                 8192
run_fast "bf16-cudagraph-4k" ""                                   4096
run_fast "fp8-specdec-0.8B"  "--quantization fp8 --speculative-config {\"model\":\"Qwen/Qwen3.5-0.8B\",\"num_speculative_tokens\":4}" 4096

echo "-----------------------------------------------------------------" >> "$LB"
echo "phase1 winner: $BEST_NAME @ ${BEST_SINGLE} tok/s single" >> "$LB"

# ---- phase 2: full benchmark on the winner ----
if [ -n "$BEST_NAME" ]; then
  drain
  h=$(launch_wait "$BEST_ARGS" "$BEST_MAXLEN" "/root/inference-demo/sweep/WINNER.serve.log")
  if [ "$h" = "1" ]; then
    $VENV/vllm bench serve --model "$MODEL" --host 127.0.0.1 --port 8000 \
      --dataset-name random --num-prompts 20 --random-input-len 128 \
      --random-output-len 256 --max-concurrency 1 > /root/inference-demo/sweep/WINNER.single.log 2>&1
    $VENV/vllm bench serve --model "$MODEL" --host 127.0.0.1 --port 8000 \
      --dataset-name random --num-prompts 160 --random-input-len 256 \
      --random-output-len 256 --max-concurrency 64 > /root/inference-demo/sweep/WINNER.agg.log 2>&1
    ws=$(getnum /root/inference-demo/sweep/WINNER.single.log "Output token throughput")
    wt=$(getnum /root/inference-demo/sweep/WINNER.single.log "Median TPOT")
    wa=$(getnum /root/inference-demo/sweep/WINNER.agg.log "Output token throughput")
    echo "WINNER $BEST_NAME  args=[$BEST_ARGS] maxlen=$BEST_MAXLEN" >> "$LB"
    echo "WINNER full: single=${ws} tok/s (TPOT ${wt}ms)  aggregate(conc64)=${wa} tok/s" >> "$LB"
  else
    echo "WINNER $BEST_NAME phase2 relaunch failed: $h" >> "$LB"
  fi
  drain
fi

echo "FASTSWEEP DONE $(date -u)" >> "$LB"
echo "ALLDONE" >> "$LB"
