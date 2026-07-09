# Raw sweep artifacts — 2026-07-09, Qwen3.5-4B on RTX 5060 Ti 16GB

Complete pull of the benchmark box's working dir (`/root/inference-demo/`) before it was destroyed. Every number in the top-level [LEADERBOARD.md](../../LEADERBOARD.md) traces to a file here.

Box: Vast.ai RTX 5060 Ti 16GB (`82.193.119.178:40016`, now terminated), vLLM 0.24.0, torch 2.11+cu130.

## Where each headline number comes from

| result | value | raw file |
| --- | --- | --- |
| bnb 4-bit — single-stream (latency winner) | 92.30 tok/s, TPOT 10.53 ms | `box-inference-demo/sweep/WINNER3.single.log` |
| bnb 4-bit — aggregate conc64 | 777.80 tok/s | `box-inference-demo/sweep/WINNER3.agg.log` |
| FP8 — single-stream (throughput winner) | 71.10 tok/s, TPOT 13.66 ms | `box-inference-demo/sweep/WINNER.single.log` |
| FP8 — aggregate conc64 | 1410.54 tok/s | `box-inference-demo/sweep/WINNER.agg.log` |
| bf16 eager — baseline aggregate | 912 tok/s | `box-inference-demo/RESULT.txt` |
| bf16 eager — baseline single-stream | 27.16 tok/s | `box-inference-demo/RESULT_SINGLE.txt` |

## Layout

- `box-inference-demo/sweep/LEADERBOARD.txt` — v2 sweep raw leaderboard (5 configs).
- `box-inference-demo/sweep/LEADERBOARD3.txt` — v3 sweep raw leaderboard (5 configs + fork).
- `box-inference-demo/sweep/<config>.single.log` — per-config `vllm bench serve` output (the tok/s source).
- `box-inference-demo/sweep/<config>.serve.log` — per-config vLLM server boot log (fit/OOM/error diagnosis).
- `box-inference-demo/sweep/WINNER*.log` / `WINNER3*.log` — the two winners' full re-benches.
- `box-inference-demo/fastsweep.sh` / `fastsweep3.sh` — the harnesses that produced the above (also mirrored, current, in `../../bench/`).
- `box-inference-demo/RESULT*.txt`, `vllm*.log`, `run_*.sh`, `sweep.sh` — earlier manual runs from before the harness existed; kept for provenance.
