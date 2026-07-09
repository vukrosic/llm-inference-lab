# LEADERBOARD — Qwen3.5-4B on RTX 5060 Ti 16GB (vLLM 0.24.0)

Baseline is bf16 eager (27.2 tok/s single-stream) — what you get if you just make the 4B boot on 16 GB. Sweeps v2+v3, 2026-07-09.

## The result forks by workload — there is no single winner

| serve for… | config | single-stream | aggregate (conc 64) | why |
| --- | --- | --- | --- | --- |
| **one user / agent** (latency) | **bnb 4-bit + CUDA graphs** | **92.3 tok/s** (3.4×) | 778 tok/s | 4-bit weights read fastest at batch 1 |
| **many users / serving** (throughput) | **FP8 + CUDA graphs** | 71.1 tok/s (2.6×) | **1410 tok/s** (1.55×) | FP8 kernels are tuned for the batched/compute-bound case |

If you only deploy one config, deploy **FP8 + CUDA graphs** — 2.6× single-stream *and* the best aggregate. Only pick bnb 4-bit when the box serves a single latency-bound stream and will never batch.

## All configs (single-stream, quick sweep bench 64 in / 96 out — apples-to-apples)

| config | single tok/s | TPOT (ms) | TTFT (ms) | agg tok/s | result | trade-off / why |
| --- | --- | --- | --- | --- | --- | --- |
| **bnb4-cudagraph** | **70.5** → **92.3** re-bench | 10.5 | 49.7 | 778 | ✅ **latency winner, 3.4×** | Online 4-bit (bitsandbytes NF4, no download). Weights ~2.5 GB → fastest batch-1 decode. Needs graphs. **Costs half the aggregate throughput** — dequant kernels aren't tuned for batching. |
| **fp8-cudagraph-8k** | **58.2** → **71.1** re-bench | 13.6 | 33.0 | **1410** | ✅ **throughput winner, 2.6× / 1.55×** | FP8 halves weights (~8.6→~4.3 GB) so CUDA-graph capture fits at 8k ctx. Best all-rounder; the default to serve. Small unmeasured FP8-weight quality loss. |
| fp8-kvfp8-cg | 58.9 | 13.6 | 33.3 | — | ✅ null (single-stream) | FP8 KV cache on top of FP8+graphs: **no single-stream change** (KV is tiny at batch 1). Its value is *fit* — frees KV memory for longer context / more concurrent streams. |
| fp8-cudagraph-16k | 58.3 | 13.6 | 33.2 | — | ✅ null | Context length has ~zero effect on single-stream speed. max-model-len is a fit/concurrency knob, not a speed knob. |
| fp8-cudagraph-2k | 58.3 | 13.6 | 32.5 | — | ✅ null | Same — 2k vs 8k vs 16k all land at 58.3. |
| bf16-eager-8k | 28.0 | 34.1 | 91.3 | 912 | ✅ baseline | The "just boot it" config: full precision, most KV headroom, zero quant risk — but no CUDA graphs, so it leaves 2–3× on the table. |
| fp8-eager-8k | 21.5 | 43.7 | 110.2 | — | ⚠️ 23% slower | FP8 alone is a *tax*, not a win — dequant overhead with no graph fusion to amortize it. FP8's value is the VRAM it frees, spent on graphs. |
| bnb4-eager | 17.0 | 55.7 | 149.6 | — | ⚠️ worst | 4-bit *without* graphs collapses — per-op dequant with nothing to fuse it. bnb's entire win depends on CUDA graphs. |
| bf16-cudagraph-4k | — | — | — | — | ❌ OOM | bf16 + graphs won't fit even at 4k ctx (378 MiB free). Graphs on 16 GB *require* a weight quant. |
| fp8-specdec-0.8B | — | — | — | — | ❌ incompatible | Draft/target embedding-dim mismatch (0.8B hidden 1024 vs 4B 2560). Needs an EAGLE head or dim-matched draft, not a flag. |

Reproducible serve commands: [bench/serve-qwen3.5-4b-16gb-THROUGHPUT.sh](bench/serve-qwen3.5-4b-16gb-THROUGHPUT.sh) (FP8) · [bench/serve-qwen3.5-4b-16gb-LATENCY.sh](bench/serve-qwen3.5-4b-16gb-LATENCY.sh) (bnb 4-bit). Harnesses: [bench/fastsweep.sh](bench/fastsweep.sh), [bench/fastsweep3.sh](bench/fastsweep3.sh).

## What these runs establish
1. **Single-stream is weight-bandwidth bound**: 4-bit > FP8 > bf16 for latency (92 > 71 > 27 tok/s), and CUDA graphs are mandatory to realize it — eager kills every quant.
2. **Latency and throughput pull opposite ways on quant choice**: the 4-bit that wins single-stream *loses* aggregate (778 vs 1410). Pick per workload.
3. **KV-cache dtype and context length are fit knobs, not speed knobs** — neither moves single-stream tok/s.
4. **Speculative decoding is real engineering here, not a flag** — the generic-draft path fails on embedding geometry; needs EAGLE or a matched draft, and a realistic-text benchmark to even measure.
