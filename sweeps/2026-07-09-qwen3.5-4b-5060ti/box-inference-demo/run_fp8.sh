#!/bin/bash
cd /root/inference-demo
R=RESULT_FP8.txt
BE="/venv/main/bin"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "START $(date)" > $R
bench(){ $BE/vllm bench serve --model Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8000 --dataset-name random --num-prompts 8 --random-input-len 256 --random-output-len 256 --max-concurrency 1 2>/dev/null | grep -iE "Output token throughput|Median TPOT|Median TTFT"; }
waithealth(){ for i in $(seq 1 72); do [ "$(curl -s -o /dev/null -w %{http_code} http://localhost:8000/health)" = "200" ] && return 0; sleep 5; done; return 1; }
pkill -9 -f "vllm serve"; sleep 4
# FP8 online quant + CUDA graphs (no enforce-eager)
setsid $BE/vllm serve Qwen/Qwen3.5-4B --quantization fp8 --max-model-len 8192 --gpu-memory-utilization 0.92 --port 8000 > vllmFP8.log 2>&1 &
if waithealth; then
  echo "=== FP8 + CUDA-graphs, single-stream (conc 1) ===" >> $R
  bench >> $R
  echo "--- mem/kv ---" >> $R
  grep -iE "Model loading took|Available KV cache|Maximum concurrency" vllmFP8.log | tail -3 >> $R
else
  echo "=== FP8 FAILED; root cause: ===" >> $R
  grep -iE "error|not supported|OutOfMemory|MiB|GiB|Unknown quant|fp8" vllmFP8.log | tail -12 >> $R
  echo "--- restoring eager bf16 server ---" >> $R
  pkill -9 -f "vllm serve"; sleep 3
  setsid $BE/vllm serve Qwen/Qwen3.5-4B --max-model-len 8192 --gpu-memory-utilization 0.92 --enforce-eager --port 8000 > vllmA3.log 2>&1 &
  waithealth
fi
echo "DONE $(date)" >> $R
