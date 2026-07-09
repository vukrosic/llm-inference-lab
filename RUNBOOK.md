# inference-deploy RUNBOOK — benchmarking vLLM on a flaky Vast.ai box

Box (2026-07-09): RTX 5060 Ti 16GB, `ssh -p 40016 root@82.193.119.178`, vLLM 0.24.0 at `/venv/main/bin/vllm`, torch 2.11+cu130, model `Qwen/Qwen3.5-4B` cached. Working dir `/root/inference-demo/`, harness `/root/inference-demo/fastsweep.sh` (v2), results `/root/inference-demo/sweep/LEADERBOARD.txt`.

## The 3 failure modes and their real fixes

### 1. SSH drops ("Connection closed by … port 40016" every other login)
sshd rate-limits repeated auths. Fix: ONE multiplexed master, every command reuses it. Master setup itself can be dropped — retry it in a loop until `ssh -O check` says "Master running".

```bash
for i in 1 2 3; do ssh -M -o ControlPath=/tmp/cm2 -o ControlPersist=900 -o ConnectTimeout=30 \
    -o StrictHostKeyChecking=no -fN -p 40016 root@82.193.119.178 && break; sleep 3; done
ssh -O check -o ControlPath=/tmp/cm2 -p 40016 root@82.193.119.178   # must print "Master running"
# every command after:
ssh -o ControlPath=/tmp/cm2 -p 40016 root@82.193.119.178 'CMD' | grep -v -E 'Welcome to vast|Have fun|AI agents'
```

Rules that follow from the drops:
- Never chain a launch and its verification in the same fragile call — launch, then verify in a separate command (process exists + output file growing). Assume any command may have half-run.
- Anything long-running goes through `setsid nohup … & ` ON THE BOX so an ssh drop can't kill it.
- ALWAYS absolute paths in detached launches. The 07:00 "sweep won't start" mystery was just `bash: fastsweep.sh: No such file or directory` — relative path, cd didn't survive.

### 2. Leaked GPU memory after killing vLLM (worker holds ~14GB → next launch OOMs at "1.7/15.47 GiB free")
`pkill -f "vllm serve"` does NOT catch the leaked worker. Kill by GPU PID, then poll until the card is actually clean:

```bash
for p in $(nvidia-smi --query-compute-apps=pid --format=csv,noheader); do kill -9 $p; done
pkill -9 -f vllm; pkill -9 -f EngineCore; pkill -9 -f spawn_main
# poll: nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits  until < 1500 MiB
```

This must run BEFORE EVERY launch, inside the harness itself (see fix log below — v1 of the harness knew this rule but didn't implement it).

### 3. 16GB fit constraints (4B model)
- Default `vllm serve Qwen/Qwen3.5-4B` OOMs: CUDA-graph capture at default max-model-len reserves ~15GB before KV.
- Always: `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`, `--gpu-memory-utilization 0.92`, and a small `--max-model-len` (4096–8192).
- bf16 fits only with `--enforce-eager` (forfeits CUDA graphs) at 8k ctx; fp8 (`--quantization fp8`) frees ~4GB of weights so graphs should fit.
- Spec decode: `--speculative-config '{"model":"Qwen/Qwen3.5-0.8B","num_speculative_tokens":4}'` (dual model — use 4k ctx).

## How to run the sweep

```bash
# 1. master up (above), 2. verify card clean, 3. launch detached with ABSOLUTE paths:
ssh -o ControlPath=/tmp/cm2 -p 40016 root@82.193.119.178 \
  'cd /root/inference-demo && setsid nohup bash /root/inference-demo/fastsweep.sh > /root/inference-demo/sweep/fast.out 2>&1 < /dev/null &'
# 4. verify in a SEPARATE call:
ssh -o ControlPath=/tmp/cm2 -p 40016 root@82.193.119.178 \
  'pgrep -af "bash /root/inference-demo/fastsweep.sh"; tail -2 /root/inference-demo/sweep/progress.txt; head -3 /root/inference-demo/sweep/LEADERBOARD.txt'
# 5. poll every ~60s for ALLDONE in LEADERBOARD.txt; progress.txt shows the current config.
#    Also check the sweep process still exists — silence ≠ running.
```

Local copy of the v2 harness: [bench/fastsweep.sh](bench/fastsweep.sh). md5 must match the box copy after upload.

## Fix log — what was wrong with the v1 harness (2026-07-09)

1. **drain() didn't kill by GPU PID** — it only pkilled by name, the exact leak mode it was built to avoid. Every fp8 attempt died on a dirty card (1.7GiB free), never on the fp8 config itself. v2: `gpukill()` (nvidia-smi compute-apps PID sweep) before pkill and re-run inside the drain-wait loop.
2. **Health wait 300s too tight** — bf16 load alone is ~115s; fp8 online-quant + CUDA-graph capture and dual-model spec-decode load can exceed 300s and would be misreported as "no-health". v2: 480s.
3. **No bf16+cudagraph config** — if fp8 is unsupported on SM12.0 consumer Blackwell, bf16+graphs at 4k ctx is the fallback winner; v1 never tested it. v2 adds `bf16-cudagraph-4k`.
4. **Launch used a relative path** — see failure mode 1.
5. **OOM detection missed vLLM's actual message** — v2 also greps "Free memory on device".

## Deliverable format

Filled table in [LEADERBOARD.md](LEADERBOARD.md): config → single-stream tok/s, median TPOT, TTFT; winner gets a full re-bench (20-prompt single + conc-64 aggregate) and its exact reproducible serve command.
