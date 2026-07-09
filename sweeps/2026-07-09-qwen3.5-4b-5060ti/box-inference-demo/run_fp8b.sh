#!/bin/bash
cd /root/inference-demo
R=RESULT_FP8.txt
BE="/venv/main/bin"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "START $(date)" > $R
gpu_used(){ nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
freegpu(){ pkill -9 -f "vllm serve" 2>/dev/null; for i in $(seq 1 20); do [ "$(gpu_used)" -lt 1500 ] && return 0; sleep 2; done; }
bench(){ $BE/vllm bench serve --model Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8000 --dataset-name random --num-prompts 8 --random-input-len 256 --random-output-len 256 --max-concurrency 1 2>/dev/null | grep -iE "Output token throughput|Median TPOT|Median TTFT"; }
waithealth(){ for i in $(seq 1 72); do [ "$(curl -s -o /dev/null -w %{http_code} http://localhost:8000/health)" = "200" ] && return 0; sleep 5; done; return 1; }
freegpu
echo "gpu_used_after_free: $(gpu_used) MiB" >> $R
setsid $BE/vllm serve Qwen/Qwen3.5-4B --quantization fp8 --max-model-len 8192 --gpu-memory-utilization 0.90 --port 8000 > vllmFP8.log 2>&1 &
if waithealth; then
  echo "=== FP8 + CUDA-graphs, single-stream (conc 1) ===" >> $R
  bench >> $R
  grep -iE "Model loading took|Available KV cache|Maximum concurrency" vllmFP8.log | tail -3 >> $R
else
  echo "=== FP8 FAILED; root cause: ===" >> $R
  grep -iE "error|not supported|OutOfMemory|GiB|quant|fp8|capability|compute" vllmFP8.log | tail -12 >> $R
  echo "--- restoring eager bf16 ---" >> $R
  freegpu
  setsid $BE/vllm serve Qwen/Qwen3.5-4B --max-model-len 8192 --gpu-memory-utilization 0.92 --enforce-eager --port 8000 > vllmA4.log 2>&1 &
  waithealth
fi
echo "DONE $(date)" >> $R
