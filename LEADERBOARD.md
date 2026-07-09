# inference-deploy LEADERBOARD — Qwen3.5-4B on RTX 5060 Ti 16GB (vLLM 0.24.0)

Single-conversation (concurrency-1) output throughput is the headline metric. Bar to beat: **27.2 tok/s** (bf16 eager baseline).

Sweep v2 launched 2026-07-09 07:10 UTC — results pending `ALLDONE`.

| config | single-stream tok/s | median TPOT (ms) | median TTFT (ms) | notes |
| --- | --- | --- | --- | --- |
| bf16-eager-8k (baseline) | 27.2 | 36.0 | 96.6 | from 06:29 run; the bar |
| fp8-eager-8k | pending | | | isolates fp8-weight effect |
| fp8-cudagraph-8k | pending | | | fp8 frees ~4GB → graphs fit |
| bf16-cudagraph-4k | pending | | | fallback if fp8 unsupported on SM12.0 |
| fp8-specdec-0.8B | pending | | | draft Qwen3.5-0.8B, k=4, 4k ctx |

Aggregate reference (eager bf16, conc 64, 256in/256out): **912 tok/s output**, median TTFT 1.24s, TPOT 53ms.

Winner's full re-bench + reproducible serve command: added when sweep completes.

Raw source of truth on the box: `/root/inference-demo/sweep/LEADERBOARD.txt`. Harness: [bench/fastsweep.sh](bench/fastsweep.sh).
