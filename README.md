# llm-inference-lab

Open benchmarks for **squeezing maximum throughput out of open LLMs on real GPUs** — how much faster than the naive `pip install vllm` default can you serve a model, and which technique (quantization, CUDA graphs, speculative decoding, batching, engine choice) moves the number most, per hardware tier.

Every result is one honest delta: **tokens/sec and TTFT at the batch the hardware can hold**, versus the untuned baseline, with the exact reproducible serve command.

## Result — Qwen3.5-4B on RTX 5060 Ti 16GB, vLLM 0.24.0

The optimal config **forks by workload** — the quant that wins single-stream latency *loses* aggregate throughput:

| serve for… | config | single-stream | aggregate (conc 64) |
| --- | --- | --- | --- |
| **one user / agent** (latency) | bnb 4-bit + CUDA graphs | **92.3 tok/s** (3.4× baseline) | 778 tok/s |
| **many users / serving** (throughput) | FP8 + CUDA graphs | 71.1 tok/s (2.6×) | **1410 tok/s** (1.55×) |

Deploy one? Deploy **FP8 + graphs** — 2.6× single-stream *and* the best aggregate. Pick bnb 4-bit only for a single latency-bound stream that never batches.

### All methods tested (single-stream, sweep bench 64 in / 96 out, apples-to-apples)

| method | single tok/s | agg tok/s | result | what it does / trade-off |
| --- | --- | --- | --- | --- |
| **bnb 4-bit + CUDA graphs** (`--quantization bitsandbytes`) | 70.5 → **92.3** re-bench | 778 | ✅ **latency winner, 3.4×** | Online 4-bit (NF4, no download). Fastest batch-1 decode (~2.5 GB weights). Needs graphs. **Costs half the aggregate throughput.** |
| **FP8 + CUDA graphs** (`--quantization fp8`) | 58.2 → **71.1** re-bench | **1410** | ✅ **throughput winner, 2.6×** | FP8 halves weights so graph capture fits at 8k ctx. Best all-rounder, the default. Small unmeasured FP8 quality loss. |
| FP8 + FP8 KV cache | 58.9 | — | ✅ null | No single-stream change — KV is tiny at batch 1. A *fit* knob (longer ctx / more concurrency), not speed. |
| FP8 + graphs @ 2k / 16k ctx | 58.3 / 58.3 | — | ✅ null | Context length has ~zero effect on single-stream speed. Fit knob, not speed knob. |
| bf16 eager (`--enforce-eager`) | 28.0 | 912 | ✅ baseline | "Just boot it": full precision, no quant risk — but no graphs, leaves 2–3× on the table. |
| FP8, no graphs (`fp8 --enforce-eager`) | 21.5 | — | ⚠️ 23% slower | FP8 alone is a *tax*, not a win. Its value is the VRAM it frees, spent on graphs. |
| bnb 4-bit, no graphs | 17.0 | — | ⚠️ worst | 4-bit without graphs collapses — bnb's win entirely depends on graphs amortizing dequant. |
| bf16 + graphs @ 4k | — | — | ❌ OOM | bf16 + graphs won't fit even at 4k (378 MiB free). Graphs on 16 GB *require* a weight quant. |
| FP8 + spec-decode (0.8B draft) | — | — | ❌ incompatible | Draft/target embedding-dim mismatch — needs EAGLE head or matched draft, not a flag. |

Full table + reproducible serve commands: [LEADERBOARD.md](LEADERBOARD.md). Method space & what's next: [ROADMAP.md](ROADMAP.md).

## Repo layout

- **[LEADERBOARD.md](LEADERBOARD.md)** — the live table: config → single-stream tok/s, TPOT, TTFT, aggregate. One row per technique.
- **[ROADMAP.md](ROADMAP.md)** — the full method space (quant, prefix caching, spec-decode, parallelism, engine choice) and the priority order, framed for enterprise local inference.
- **[RUNBOOK.md](RUNBOOK.md)** — how to benchmark on a flaky rented GPU box without losing your mind: SSH multiplexing, killing leaked GPU workers, 16GB fit flags. The operational lessons.
- **[bench/](bench/)** — the harnesses. `fastsweep.sh` (multi-config single-stream sweep + leaderboard), `serve-*.sh` (reproducible serve commands).
- **[reports/](reports/)** — per-(model, GPU) writeups. Each is both the research artifact and a deployment reference.
- **[LEDGER.md](LEDGER.md)** — append-only, one row per experiment iteration.

## Hardware tiers (filling in)

| GPU | VRAM | model class that fits | status |
| --- | --- | --- | --- |
| RTX 5060 Ti | 16GB | 4B bf16 / ~14B 4-bit | baseline done, technique sweep running |
| RTX 4090 | 24GB | 7–14B / 32B 4-bit | planned |
| A100 / H100 | 80GB | 70B 4-bit / 32B full | planned |

## Method

1. **Baseline** — stand up an open model on a real GPU with default settings; record tok/s, TTFT, OOM/fit.
2. **Tune** — quantization (FP8/AWQ/GPTQ/GGUF), CUDA graphs vs enforce-eager, batching, KV/paged config, chunked prefill → record the delta at each step.
3. **Advanced** — speculative decoding (draft model), custom kernels, multi-GPU.
4. **Report** — per-tier writeup with figures and the exact config. Reproducible or it doesn't count.

Reproducibility rule: every number in this repo has a serve command in `bench/` and a `vllm bench serve` line that regenerates it.
