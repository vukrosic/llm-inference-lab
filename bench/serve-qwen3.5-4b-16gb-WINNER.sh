#!/bin/bash
# WINNER config — Qwen3.5-4B on RTX 5060 Ti 16GB, vLLM 0.24.0
# 71.1 tok/s single-stream (2.6x the bf16-eager baseline), 1410 tok/s aggregate @ conc64.
# FP8 weights halve VRAM (~8.6->~4.3GB) so CUDA-graph capture fits at 8k ctx;
# graphs cut per-token overhead (TPOT 34->13.7ms). enforce-eager is NOT set (graphs on).
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec vllm serve Qwen/Qwen3.5-4B \
  --quantization fp8 \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.92 \
  --port 8000 \
  --served-model-name qwen3.5-4b

# Reproduce the numbers:
#   single-stream:  vllm bench serve --model qwen3.5-4b --host 127.0.0.1 --port 8000 \
#     --dataset-name random --num-prompts 20 --random-input-len 128 --random-output-len 256 --max-concurrency 1
#   aggregate:      vllm bench serve --model qwen3.5-4b --host 127.0.0.1 --port 8000 \
#     --dataset-name random --num-prompts 160 --random-input-len 256 --random-output-len 256 --max-concurrency 64
