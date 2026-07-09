# ROADMAP — methods to benchmark & ship

The product: take an enterprise's **own GPUs** + **open weights**, and extract the maximum speed/fit the hardware allows — with a trust layer proving quality didn't drop. This file is the full method space and the priority order.

## The frame

Every enterprise workload optimizes for exactly one of three things; every method below serves one:

- **Fit** — run a bigger/better model on the GPUs they already own (32B on 24 GB, 70B on 2×A100).
- **Latency** — TTFT + per-token speed for a single user (chat, agents). The single-stream metric.
- **Throughput / cost-per-token** — tokens/sec across many concurrent users (RAG, batch, internal API).

Plus a fourth that is the **moat, not a knob**: **accuracy** — proving the optimization didn't degrade quality. No enterprise ships a quant they can't trust.

## Method space

| category | methods | lever | status |
| --- | --- | --- | --- |
| Weight quant | FP8 ✅, INT4 AWQ, GPTQ, bitsandbytes NF4 🔬, INT8, GGUF | fit + latency | partial |
| Activation quant (W8A8) | FP8 W8A8, SmoothQuant, INT8 — quantizes *compute*, not just memory | throughput / prefill | ❌ |
| KV-cache quant | FP8 KV 🔬, INT8 KV, KVQuant | fit (longer ctx / more concurrency) | testing |
| Prefix caching | automatic prefix caching, RadixAttention (SGLang) | throughput — reuse shared system prompt / RAG ctx | ❌ **top gap** |
| Chunked prefill | interleave prefill + decode | latency SLA under load | ❌ |
| Speculative decoding | n-gram / prompt-lookup, EAGLE-3, Medusa, MTP, draft-model | latency (single-stream) | tried (draft failed), deferred |
| Batching / scheduling | continuous batching ✅, max-num-seqs, **admission control / priority** | throughput + P99 tail | P99 unaddressed |
| Compilation / kernels | CUDA graphs ✅, torch.compile, Marlin / Machete, custom Triton | latency + throughput | partial |
| Parallelism | tensor-parallel, pipeline, expert (MoE), CPU/disk offload | fit + scale (multi-GPU) | ❌ **24/80 GB tiers need it** |
| Engine choice | vLLM ✅, SGLang, TensorRT-LLM, LMDeploy, llama.cpp | meta — "which stack" | single-engine |
| Model-level | distillation, 2:4 sparsity, MoE, right-sizing | all | later |

Legend: ✅ done · 🔬 in current sweep · ❌ not started.

## Priority order (why, in enterprise terms)

1. **Prefix caching** — highest value/effort ratio. Enterprise traffic reuses the same multi-k-token system prompt / RAG context every request; caching it cuts most of the prefill cost. Essentially a vLLM flag. Maps directly to "your RAG app gets Nx cheaper."
2. **Accuracy / quality evals per optimization** — the trust pillar and the real moat. "4-bit is 21% faster" is unsellable without "quality dropped 0.3%." Reuse the lab lm-eval harness → a quality-vs-speed curve per method. Without this the leaderboard is half a product.
3. **Speculative decoding on realistic data** — n-gram now (no training), EAGLE-3 later (best acceptance rate). The chat-latency lever. The random-token bench cannot show it — needs ShareGPT / real text.
4. **Concurrency-vs-latency curve + admission control** — we already exposed the flaw (P99 TTFT 16.8 s at conc-64). What an enterprise buys is "throughput at *your* latency SLA" — a curve, not a point.
5. **Tensor / pipeline parallelism on 24 GB & 80 GB tiers** — everything so far is one 16 GB card. The paying hardware is 2-8 GPUs running 32B-70B; TP/PP is how those fit and scale.
6. **W8A8 activation quant + Marlin kernels** — speeds the *compute* (prefill + aggregate throughput), where weight-only quant does nothing (it only helps memory-bound decode).
7. **Cross-engine benchmark (SGLang, TensorRT-LLM)** — answer "vLLM or TensorRT-LLM?" per hardware tier.

## What each metric responds to (so we test the right thing)

- **Single-stream tok/s** is weight-bandwidth bound at batch 1 → weight quant (4-bit > FP8 > bf16) + CUDA graphs + speculative decoding.
- **Aggregate tok/s** is compute + scheduling bound → activation quant, prefix caching, batching config, chunked prefill.
- **Fit** is memory bound → weight quant + KV quant + parallelism + offload.
- **P99 TTFT** is queueing bound → admission control, chunked prefill, concurrency caps.

A benchmark that reports only one of these hides the trade the enterprise is actually making.
