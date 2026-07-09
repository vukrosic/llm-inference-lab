# llm-inference-lab

Open benchmarks for **squeezing maximum throughput out of open LLMs on real GPUs** — how much faster than the naive `pip install vllm` default can you serve a model, and which technique (quantization, CUDA graphs, speculative decoding, batching, engine choice) moves the number most, per hardware tier.

Every result is one honest delta: **tokens/sec and TTFT at the batch the hardware can hold**, versus the untuned baseline, with the exact reproducible serve command.

## Headline result so far

**Qwen3.5-4B on an RTX 5060 Ti (16GB, ~$0.15/hr Vast.ai box), vLLM 0.24.0**

| metric | value |
| --- | --- |
| Aggregate output throughput (conc 64) | **912 tok/s** (peak 1357) |
| Single-stream output throughput (conc 1) | **27.2 tok/s** (baseline, being beaten) |
| Median TPOT | 53 ms aggregate / 36 ms single |

The 4B "should" fit in 8GB of weights but **OOMs on default vLLM** on 16GB — CUDA-graph capture reserves ~15GB before the KV cache. Getting it to run at all takes `--enforce-eager` + `expandable_segments`. Getting it *fast* is the research. See [LEADERBOARD.md](LEADERBOARD.md).

## Repo layout

- **[LEADERBOARD.md](LEADERBOARD.md)** — the live table: config → single-stream tok/s, TPOT, TTFT, aggregate. One row per technique.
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
