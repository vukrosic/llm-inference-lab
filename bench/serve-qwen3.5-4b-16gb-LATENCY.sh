#!/bin/bash
# LATENCY config — Qwen3.5-4B on RTX 5060 Ti 16GB, vLLM 0.24.0
# 92.3 tok/s single-stream (3.4x the bf16-eager baseline), TPOT 10.5ms.
# 4-bit weights (bitsandbytes online NF4, no checkpoint download) read faster than
# FP8 at batch 1 (decode is weight-bandwidth bound). CUDA graphs are REQUIRED —
# without them bnb collapses to 17 tok/s (per-op dequant overhead).
# TRADE-OFF: aggregate throughput at conc64 is only ~778 tok/s (vs 1410 for FP8) —
# bnb's dequant kernels are not tuned for the compute-bound batched case.
# Use this ONLY for single-user / agent / latency-bound serving. For many concurrent
# users, use serve-qwen3.5-4b-16gb-WINNER.sh (FP8) instead.
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
exec vllm serve Qwen/Qwen3.5-4B \
  --quantization bitsandbytes \
  --max-model-len 8192 \
  --gpu-memory-utilization 0.92 \
  --port 8000 \
  --served-model-name qwen3.5-4b
