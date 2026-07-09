#!/bin/bash
cd /root/inference-demo
R=RESULT_SINGLE.txt
BE="/venv/main/bin"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "START $(date)" > $R
bench(){ $BE/vllm bench serve --model Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8000 --dataset-name random --num-prompts 8 --random-input-len 256 --random-output-len 256 --max-concurrency 1 2>/dev/null | grep -iE "Output token throughput|Mean TPOT|Median TPOT|Mean TTFT|Median TTFT"; }
waithealth(){ for i in $(seq 1 60); do [ "$(curl -s -o /dev/null -w %{http_code} http://localhost:8000/health)" = "200" ] && return 0; sleep 5; done; return 1; }
# A) current server = eager. make sure it is up.
if ! waithealth; then pkill -9 -f "vllm serve"; sleep 3; setsid $BE/vllm serve Qwen/Qwen3.5-4B --max-model-len 8192 --gpu-memory-utilization 0.92 --enforce-eager --port 8000 > vllmA.log 2>&1 & waithealth; fi
echo "=== A: EAGER, single-stream (conc 1) ===" >> $R
bench >> $R
# B) restart with CUDA graphs on, small max-num-seqs so capture fits
pkill -9 -f "vllm serve"; sleep 4
setsid $BE/vllm serve Qwen/Qwen3.5-4B --max-model-len 4096 --max-num-seqs 16 --gpu-memory-utilization 0.92 --port 8000 > vllmB.log 2>&1 &
if waithealth; then
  echo "=== B: CUDA-GRAPHS (max-num-seqs 16, max-len 4096), single-stream (conc 1) ===" >> $R
  bench >> $R
else
  echo "=== B: FAILED to boot (likely OOM); tail: ===" >> $R
  tail -8 vllmB.log >> $R
  echo "--- restoring eager server ---" >> $R
  pkill -9 -f "vllm serve"; sleep 3
  setsid $BE/vllm serve Qwen/Qwen3.5-4B --max-model-len 8192 --gpu-memory-utilization 0.92 --enforce-eager --port 8000 > vllmA2.log 2>&1 &
  waithealth
fi
echo "DONE $(date)" >> $R
