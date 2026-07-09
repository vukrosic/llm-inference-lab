#!/bin/bash
# inference-deploy config sweep + leaderboard, self-contained, detached-safe.
# Per config: drain GPU -> launch vllm -> wait /health -> bench single(conc1) + agg(conc64)
#             -> append leaderboard row -> kill. One config's failure never stops the sweep.
set +e
cd /root/inference-demo || exit 1
mkdir -p sweep
VENV=/venv/main/bin
MODEL="Qwen/Qwen3.5-4B"
LB=/root/inference-demo/sweep/LEADERBOARD.txt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "SWEEP START $(date -u)" > "$LB"
printf "%-22s | %-8s | %-8s | %-8s | %-8s | %s\n" \
  "config" "single" "agg" "med_TPOT" "med_TTFT" "notes" >> "$LB"
echo "-------------------------------------------------------------------------------" >> "$LB"

drain() {
  pkill -9 -f "vllm serve" 2>/dev/null
  pkill -9 -f "EngineCore" 2>/dev/null
  for i in $(seq 1 40); do
    u=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1)
    [ -z "$u" ] && u=99999
    if [ "$u" -lt 1500 ]; then return 0; fi
    sleep 2
  done
  return 1
}

# parse a "Label: NN.NN" style metric from a bench log
getnum() { grep -a "$2" "$1" | tail -1 | grep -oE '[0-9]+\.[0-9]+' | tail -1; }

run_cfg() {
  local name="$1"; shift
  local args="$1"; shift
  local maxlen="$1"; shift
  local log="/root/inference-demo/sweep/${name}.serve.log"
  local sb="/root/inference-demo/sweep/${name}.single.log"
  local ab="/root/inference-demo/sweep/${name}.agg.log"
  echo "### $name : args=[$args] maxlen=$maxlen  $(date -u)" >> "$LB.progress"

  drain || { printf "%-22s | %-8s | %-8s | %-8s | %-8s | %s\n" "$name" "-" "-" "-" "-" "drain-failed" >> "$LB"; return; }

  setsid $VENV/vllm serve "$MODEL" $args --max-model-len "$maxlen" \
    --gpu-memory-utilization 0.92 --port 8000 > "$log" 2>&1 &
  local pid=$!

  # wait for health (max 6 min for cold model load)
  local ok=0
  for i in $(seq 1 180); do
    if curl -sf http://127.0.0.1:8000/health >/dev/null 2>&1; then ok=1; break; fi
    if ! kill -0 $pid 2>/dev/null; then break; fi
    sleep 2
  done
  if [ "$ok" != "1" ]; then
    local why="no-health"
    grep -qa "out of memory\|OutOfMemory\|CUDA out of memory" "$log" && why="OOM"
    grep -qa "ValueError\|Unknown quant\|not supported\|Unsupported" "$log" && why="unsupported"
    printf "%-22s | %-8s | %-8s | %-8s | %-8s | %s\n" "$name" "-" "-" "-" "-" "$why" >> "$LB"
    pkill -9 -f "vllm serve" 2>/dev/null; sleep 2
    return
  fi

  # single-stream: conc 1
  $VENV/vllm bench serve --model "$MODEL" --host 127.0.0.1 --port 8000 \
    --dataset-name random --num-prompts 12 --random-input-len 128 \
    --random-output-len 160 --max-concurrency 1 > "$sb" 2>&1
  local single=$(getnum "$sb" "Output token throughput")
  local tpot=$(getnum "$sb" "Median TPOT")
  local ttft=$(getnum "$sb" "Median TTFT")

  # aggregate: conc 64
  $VENV/vllm bench serve --model "$MODEL" --host 127.0.0.1 --port 8000 \
    --dataset-name random --num-prompts 160 --random-input-len 256 \
    --random-output-len 256 --max-concurrency 64 > "$ab" 2>&1
  local agg=$(getnum "$ab" "Output token throughput")

  printf "%-22s | %-8s | %-8s | %-8s | %-8s | %s\n" \
    "$name" "${single:--}" "${agg:--}" "${tpot:--}" "${ttft:--}" "ok" >> "$LB"

  pkill -9 -f "vllm serve" 2>/dev/null; sleep 2
}

# ---- configs ----
run_cfg "bf16-eager-8k"       "--enforce-eager"                                 8192
run_cfg "fp8-eager-8k"        "--quantization fp8 --enforce-eager"              8192
run_cfg "fp8-cudagraph-4k"    "--quantization fp8"                              4096
run_cfg "bf16-cudagraph-2k"   "--max-num-seqs 8"                                2048
run_cfg "fp8-cudagraph-8k"    "--quantization fp8"                              8192
run_cfg "fp8-specdec-0.8B"    "--quantization fp8 --speculative-config {\"model\":\"Qwen/Qwen3.5-0.8B\",\"num_speculative_tokens\":4}" 4096

echo "SWEEP DONE $(date -u)" >> "$LB"
echo "ALLDONE" >> "$LB"
