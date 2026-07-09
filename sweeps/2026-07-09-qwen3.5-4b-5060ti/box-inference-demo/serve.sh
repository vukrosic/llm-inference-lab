#!/bin/bash
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec /venv/main/bin/vllm serve Qwen/Qwen3.5-4B --max-model-len 8192 --gpu-memory-utilization 0.92 --enforce-eager --port 8000
