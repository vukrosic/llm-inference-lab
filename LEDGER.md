# llm-inference-lab — LEDGER (append-only, one row per iteration)

| date | box | model | change | result | note |
| --- | --- | --- | --- | --- | --- |
| 2026-07-09 | 5060Ti 16GB | Qwen3.5-4B | default vLLM 0.24 (gpu-util 0.90, cudagraph) | **OOM** at KV-cache profiling (~15.2GB reserved by cudagraph before KV) | default doesn't fit a 4B on 16GB |
| 2026-07-09 | 5060Ti 16GB | Qwen3.5-4B | + `--enforce-eager` + `expandable_segments`, util 0.92 | boots; weights 8.58GiB, KV 3.85GiB=102K tok, 12.5x max concurrency | fits |
| 2026-07-09 | 5060Ti 16GB | Qwen3.5-4B | **baseline bench** (200 req, 256in/256out, conc 64) | **912 tok/s output / 1824 tok/s total**; 3.56 req/s; median TTFT 1.24s, TPOT 53ms | eager baseline |
| 2026-07-09 | 5060Ti 16GB | Qwen3.5-4B | single-stream baseline (conc 1) | **27.2 tok/s**, median TPOT 36ms, TTFT 96.6ms | the single-stream bar to beat |
| 2026-07-09 | 5060Ti 16GB | Qwen3.5-4B | fastsweep v2: **fp8 + CUDA graphs** | **71.1 tok/s single (2.6x), 1410 tok/s agg (1.55x)**, TPOT 13.7ms | winner; fp8 frees VRAM so graphs fit at 8k |
| 2026-07-09 | 5060Ti 16GB | Qwen3.5-4B | fp8 eager (no graphs) | 21.5 tok/s single | SLOWER than bf16 eager — fp8 alone is a tax, not a speedup |
| 2026-07-09 | 5060Ti 16GB | Qwen3.5-4B | bf16 + CUDA graphs @4k | OOM (378MiB free) | graphs need the fp8 weight cut to fit on 16GB |
| 2026-07-09 | 5060Ti 16GB | Qwen3.5-4B | fp8 + spec-decode (0.8B draft) | incompatible | draft/target embed dim mismatch (1024 vs 2560), not a flag |
| 2026-07-09 | 5060Ti 16GB | Qwen3.5-4B | **bnb 4-bit (NF4) + CUDA graphs** | **92.3 tok/s single (3.4x)**, agg 778, TPOT 10.5ms | latency winner; 4-bit weights fastest at batch1; needs graphs |
| 2026-07-09 | 5060Ti 16GB | Qwen3.5-4B | bnb 4-bit, no graphs | 17.0 tok/s single | worst config — bnb win depends entirely on CUDA graphs |
| 2026-07-09 | 5060Ti 16GB | Qwen3.5-4B | fp8 + fp8 KV cache | 58.9 tok/s single (= fp8 alone) | null: KV dtype is a fit knob, not a single-stream speed knob |
| 2026-07-09 | 5060Ti 16GB | Qwen3.5-4B | fp8 + graphs @ 2k / 16k ctx | 58.3 / 58.3 tok/s | null: max-model-len has ~zero effect on single-stream speed |
| 2026-07-09 | 5060Ti 16GB | Qwen3.5-4B | **FORK** | latency=bnb4 92.3 tok/s vs throughput=fp8 1410 agg | quant that wins single-stream loses aggregate; pick per workload |
