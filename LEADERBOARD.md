# LEADERBOARD — Qwen3.5-4B on RTX 5060 Ti 16GB (vLLM 0.24.0)

Single-conversation (concurrency-1) output throughput is the headline metric. Bar to beat: the bf16 eager baseline. Sweep v2, 2026-07-09.

| config | single tok/s | TPOT (ms) | TTFT (ms) | result | trade-off / why |
| --- | --- | --- | --- | --- | --- |
| **fp8-cudagraph-8k** | **58.2** | **13.6** | **33.0** | ✅ **winner, 2.1×** | FP8 halves the weights (~8.6→~4.3 GB), which is exactly the room CUDA-graph capture needs to fit at full 8k context. Graphs cut per-token overhead → TPOT 34→13.6 ms. Cost: FP8-weight quality loss (small for a 4B, unmeasured here). This is the config to serve. |
| bf16-eager-8k | 28.0 | 34.1 | 91.3 | ✅ baseline | The "just make it boot" config — most KV headroom (bf16, 8k ctx), full weight precision, no quant risk. But no CUDA graphs means it leaves ~2× single-stream speed on the table. Safe default, not a fast one. |
| fp8-eager-8k | 21.5 | 43.7 | 110.2 | ⚠️ slower | Shows FP8 alone is not a speedup: dequant overhead with no graph fusion to amortize it → **23% slower than bf16 eager**. FP8's value is the VRAM it frees, not raw speed. Pointless unless you spend that VRAM on CUDA graphs (the winner row). Don't ship this. |
| bf16-cudagraph-4k | — | — | — | ❌ OOM | The control that proves the mechanism: bf16 + CUDA graphs **won't fit even at 4k context** (378 MiB free, needed ~1 GB more). CUDA graphs on a 16 GB card *require* the FP8 weight savings — you can't get graphs on bf16 here at any usable context. |
| fp8-specdec-0.8B | — | — | — | ❌ incompatible | Draft/target mismatch, not OOM: Qwen3.5-0.8B (hidden 1024) can't be loaded as a drafter for the 4B (hidden 2560) — vLLM copies draft weights into the target's vocab-embedding param and the dims don't match. Needs an EAGLE-style head or a dim-compatible draft, not just a smaller Qwen. Spec-decode for this pair is not a config flag away. |

**Winner full re-bench** (`fp8-cudagraph-8k`, longer bench): **71.1 tok/s single-stream** (128 in / 256 out, TPOT 13.7 ms) — 2.6× the 27.2 tok/s bf16-eager baseline — and **1410 tok/s aggregate** at concurrency 64 (256/256), vs 912 for the eager baseline (1.55×). Reproducible command: [bench/serve-qwen3.5-4b-16gb-WINNER.sh](bench/serve-qwen3.5-4b-16gb-WINNER.sh).

The per-config table above uses the fast sweep bench (64 in / 96 out) so all configs are apples-to-apples; the winner's headline 71.1 is its fuller re-bench.

## What this run establishes
1. **On 16 GB, the single-stream win comes from CUDA graphs, and FP8 is the enabler, not the speedup.** FP8-eager is *slower* than bf16-eager; FP8-cudagraph is 2.1× faster than bf16-eager. The bf16-cudagraph OOM shows graphs can't fit without the FP8 weight cut.
2. **Speculative decoding is a real engineering task here, not a flag.** A generic smaller Qwen draft fails on embedding geometry; getting spec-decode requires a matched/EAGLE draft.

Reproduce: winner serve command lands in [bench/](bench/) after the phase-2 re-bench. Harness: [bench/fastsweep.sh](bench/fastsweep.sh). Raw source of truth on the box: `/root/inference-demo/sweep/LEADERBOARD.txt`.
