#!/bin/bash
# Qwen3.5-4B on a 16GB consumer GPU (RTX 5060 Ti), vLLM 0.24.
# Default vLLM OOMs here: CUDA-graph capture reserves ~15GB before KV cache.
# --enforce-eager drops graph capture (~6GB back) so KV cache fits.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec vllm serve Qwen/Qwen3.5-4B \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.92 \
  --enforce-eager \
  --port 8000 \
  --served-model-name qwen3.5-4b

# Benchmark it:
#   vllm bench serve --model qwen3.5-4b --host 127.0.0.1 --port 8000 \
#     --dataset-name random --num-prompts 200 --random-input-len 256 \
#     --random-output-len 256 --max-concurrency 64
