# llm-inference-lab

Open benchmarks for **squeezing maximum throughput out of open LLMs on real GPUs** — how much faster than the naive `pip install vllm` default can you serve a model, and which technique (quantization, CUDA graphs, speculative decoding, batching, engine choice) moves the number most, per hardware tier.

Every result is one honest delta: **tokens/sec and TTFT at the batch the hardware can hold**, versus the untuned baseline, with the exact reproducible serve command.

## Methods tried — Qwen3.5-4B on RTX 5060 Ti 16GB, vLLM 0.24.0

Single-conversation (concurrency-1) output throughput. Baseline is bf16 eager — what you get if you just make the 4B boot on 16 GB. Sweep bench: 64 in / 96 out, all configs apples-to-apples.

| # | method | single tok/s | TPOT (ms) | result | what it does / trade-off |
| --- | --- | --- | --- | --- | --- |
| 1 | **FP8 weights + CUDA graphs** (`--quantization fp8`) | **58.2** → **71.1** re-bench | 13.6 | ✅ **winner, 2.6×** | FP8 halves the weights (~8.6→~4.3 GB) — exactly the room CUDA-graph capture needs to fit at 8k ctx. Graphs cut per-token overhead (TPOT 34→13.6 ms). Cost: small FP8-weight quality loss (unmeasured). **The config to serve.** |
| 2 | bf16 eager (`--enforce-eager`) | 28.0 | 34.1 | ✅ baseline | The "just boot it" config: full precision, most KV headroom, zero quant risk — but no CUDA graphs, so it leaves ~2× on the table. |
| 3 | FP8 weights, no graphs (`--quantization fp8 --enforce-eager`) | 21.5 | 43.7 | ⚠️ 23% slower | Proves FP8 alone is a *tax*, not a win — dequant overhead with no graph fusion to amortize it. FP8's value is the VRAM it frees, spent on graphs (row 1), not raw speed. |
| 4 | bf16 + CUDA graphs (4k ctx) | — | — | ❌ OOM | The control: bf16 + graphs **won't fit even at 4k ctx** (378 MiB free). CUDA graphs on 16 GB *require* the FP8 weight cut. This is *why* row 1 works and bf16 can't copy it. |
| 5 | FP8 + speculative decode, Qwen3.5-0.8B draft | — | — | ❌ incompatible | Draft/target embedding-dim mismatch (0.8B hidden 1024 vs 4B 2560) — not a config flag. Needs an EAGLE-style head or a dim-matched draft. |

**Next round (running / planned):** 4-bit weights via bitsandbytes online-quant (no checkpoint download; half the FP8 weight-read bandwidth → the biggest remaining single-stream lever), FP8 KV cache, context-length sweep, and a *fair* speculative-decode test on realistic (non-random) text. See [LEADERBOARD.md](LEADERBOARD.md) for the always-current table + aggregate numbers.

The 4B "should" fit in 8 GB of weights but **OOMs on default vLLM** on 16 GB — CUDA-graph capture reserves ~15 GB before the KV cache. Getting it to run at all takes the FP8-weight cut + `expandable_segments`. Getting it *fast* is the research.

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
