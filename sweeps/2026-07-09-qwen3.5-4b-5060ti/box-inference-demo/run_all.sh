#!/bin/bash
cd /root/inference-demo
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
echo "START $(date)" > RESULT.txt
pkill -9 -f "vllm serve" 2>/dev/null; sleep 3
# start server detached
setsid /venv/main/bin/vllm serve Qwen/Qwen3.5-4B --max-model-len 8192 --gpu-memory-utilization 0.92 --enforce-eager --port 8000 > vllm.log 2>&1 &
# wait health up to 5 min
for i in $(seq 1 60); do
  [ "$(curl -s -o /dev/null -w %{http_code} http://localhost:8000/health 2>/dev/null)" = "200" ] && { echo "READY ~$((i*5))s" >> RESULT.txt; break; }
  sleep 5
done
if [ "$(curl -s -o /dev/null -w %{http_code} http://localhost:8000/health 2>/dev/null)" != "200" ]; then echo "SERVER_FAILED" >> RESULT.txt; tail -20 vllm.log >> RESULT.txt; exit 1; fi
# benchmark
/venv/main/bin/vllm bench serve --model Qwen/Qwen3.5-4B --host 127.0.0.1 --port 8000 --dataset-name random --num-prompts 200 --random-input-len 256 --random-output-len 256 --max-concurrency 64 > bench.log 2>&1
echo "===== BENCH =====" >> RESULT.txt
grep -iE "Successful|Benchmark duration|Request throughput|Output token throughput|Total Token thr|Mean TTFT|Median TTFT|P99 TTFT|Mean TPOT|Median TPOT" bench.log >> RESULT.txt
echo "DONE $(date)" >> RESULT.txt
