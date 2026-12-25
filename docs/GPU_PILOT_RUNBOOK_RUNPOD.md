# GPU runs on RunPod (written 2026-12-23; updated after the RTX 4090 pilot)

**Done:** 2026-12-23, 2x RTX 4090 pod, 2-GPU pilot. Recorded result: **FAIL** (client CPU 76.9% of
one core; rule < 70%). See [GPU_PILOT_RTX4090_20261223.md](GPU_PILOT_RTX4090_20261223.md).

**Done (2026-12-25):** 2x A40 pod, pilot **PASS** and the 2gpu matrix, 42/42 runs; see
[GPU_RESULTS.md](GPU_RESULTS.md). That pod had no separate `/workspace` volume (risk accepted by
the user for that session). The 2026-12-23 note "not scheduled, no more GPU runs" was replaced by
the user's decision for that session.

**Next, only with the user's OK (plan changed 2026-12-23): one 2-GPU pod.** First the pilot again with
the new measurement settings. Then `scale_cuda.py all --mode 2gpu` (42 of the 84 runs, those valid with
1 or 2 workers), **only after a pilot PASS and the user's OK**. Plan, dropped runs ("not tested on
GPU") and time: [GPU_2GPU_PLAN.md](GPU_2GPU_PLAN.md). The 4-GPU plan stays at the end of this page,
for a later session.

The user creates, stops and deletes pods. Never push; the code travels as a local bundle. No
engine or gateway code, threshold or pass rule changes on the pod. If a setup or bench script
breaks, fix only that script, show the diff and record it.

## Measurement settings (fixed 2026-12-23, before any new run)

Every run: 60 s of steady closed-loop load, 3 repetitions (pilot and matrix), the same settings for
ours and llama-server. The client runs as `ceil(concurrency/4)` processes. CPU is read from
`/proc/<pid>/stat` over the load period only. The 70% limit applies to each client process; the
total is reported. Pilot scaling uses the median of the 3 reps. Details:
[GPU_PILOT_RTX4090_20261223.md](GPU_PILOT_RTX4090_20261223.md#measurement-settings-for-the-next-gpu-run-written-2026-12-23-before-any-new-run).

## Console settings (one pod, Secure Cloud, On-Demand)

| Setting | 2-GPU pod (pilot, then 2gpu mode) |
|---|---|
| Cloud / pricing | Secure Cloud, On-Demand (not Spot/interruptible) |
| GPU | 2x of **one** model, used for both the pilot and the matrix (the calibration is per GPU model). RTX 4090 matches the 2026-12-23 pilot; L4 matches the original plan |
| Image (template) | a RunPod PyTorch image with the CUDA **devel** toolkit (`nvcc`), for example `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` (the 2026-12-23 image worked with CUDA 13.2) |
| Container disk | 30 GB (system packages; **wiped when the pod stops**) |
| **Volume disk, mounted at `/workspace`** | **60 GB, required.** Holds code, builds (~5 GB), model (1.1 GB), traces and results; kept when the pod stops. The 2026-12-23 pod had **no** volume disk, so a stop wiped everything not yet copied |
| Minimum vCPUs | **16** (2 workers or llama-servers × 4 threads, up to 4 client processes, gateway, builds). 2026-12-23 pod: 35 |
| Minimum RAM | **32 GB** available to the pod (pilot and 2gpu preflight check it, container limit included; llama-server may hold 8 GiB of prompt cache each) |
| Ports | TCP 22 only ("SSH over exposed TCP"); no HTTP ports |
| Environment variables | none |

The vCPU and RAM shown on the GPU card are what the pod gets. Read the hourly price on the card
before deploying. The plan needs about 2 h 06 min; hard deadline start + 2 h 45 min.

**SSH over exposed TCP:** add your SSH public key under Settings -> SSH Public Keys before
deploying, and keep TCP port 22 exposed in the template. After the pod starts, Connect -> "SSH over
exposed TCP" shows a command like `ssh root@<IP> -p <PORT> -i ~/.ssh/id_ed25519`. Use that one,
not the proxied "basic SSH", because `scp` needs the direct TCP connection.

On the Mac, set once (bash or zsh):

```sh
cd ~/Documents/projects/llm-inference
POD='root@<IP>'; PORT=<PORT>; KEY=~/.ssh/id_ed25519
BUNDLE=dist/llm-inference-gpu-<commit>.tar.gz; shasum -a 256 "$BUNDLE"
```

## Step 4: manual stop plan (no auto-stop)

On 2026-12-23, `runpodctl` 1.14.15 inside the pod answered **Unauthorized** to `runpodctl get pod`.
That happened with the pod's own injected key, both from the environment and after
`runpodctl config --apiKey`. A timer that calls `runpodctl stop pod` would therefore fail silently.
**The plan is a manual stop from the console by the user.** Do not ask the user for an API key.

Before the pod is created, write down:

1. **Start time** (when the pod shows Running).
2. **Hard deadline** = start + **2 h 45 min** for the 2-GPU plan. The user sets an alarm for 15
   minutes before it.
3. **Checkpoints.** Results are copied to the Mac (Step 8 command) after setup, after validate,
   **after the pilot verdict, and every 20 minutes during the matrix**.
4. **Stop rule.** When the work is done, or at the deadline minus 15 minutes (whichever comes
   first), copy the results one last time, then tell the user plainly: **"STOP THE POD NOW"**. A run
   that cannot finish by then is abandoned, not squeezed in. `scale_cuda.py run --resume` can
   continue the matrix on a later start (add `--mode 2gpu`), because results live on `/workspace`.
5. If SSH stops answering, the user stops the pod from the console. Results already on `/workspace`
   are kept; copy them after a restart. A stopped pod restarts on the same machine, and its GPUs
   may be taken in the meantime.

Read-only check, for the record only (the plan does not depend on it):

```sh
command -v runpodctl && runpodctl version
POD_ID=$(tr '\0' '\n' < /proc/1/environ | sed -n 's/^RUNPOD_POD_ID=//p'); echo "pod: $POD_ID"  # ssh sessions lack RUNPOD_*
runpodctl get pod "$POD_ID" >/dev/null 2>&1 && echo "API ok" || echo "API not usable: manual stop only"
```

Stopping a pod keeps `/workspace` (billed as stopped-pod storage) and wipes the container disk.

## Step 5: check the pod meets the requirements

```sh
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv
nvidia-smi | head -4                       # CUDA version supported by the driver
nvcc --version | tail -2                   # CUDA toolkit
nproc; cat /sys/fs/cgroup/cpu.max 2>/dev/null || cat /sys/fs/cgroup/cpu/cpu.cfs_quota_us
free -g; cat /sys/fs/cgroup/memory.max 2>/dev/null || cat /sys/fs/cgroup/memory/memory.limit_in_bytes
df -h /workspace /
mountpoint /workspace || df -P /workspace / | awk 'NR>1{print $1, $6}'  # /workspace must be its own volume
```

Stop (and stop the pod) unless: 2 GPUs of the chosen model with >= 16 GB each, a CUDA 12 or 13
toolkit present, vCPUs and RAM (container limits) at least the table's minimum, `/workspace` on
its own volume (not the container disk) with >= 30 GB free.

## Step 6: copy the bundle and set up

```sh
scp -P "$PORT" -i "$KEY" "$BUNDLE" "$POD":/workspace/         # on the Mac
```

On the pod:

```sh
cd /workspace && sha256sum llm-inference-gpu-*.tar.gz       # must equal the Mac's SHA-256
tar xzf llm-inference-gpu-*.tar.gz && cd llm-inference
command -v tmux || apt-get install -y tmux                  # container disk; root, no sudo
scripts/setup_cuda_host.sh 2>&1 | tee /workspace/setup-console.log
```

Setup prints the container's real CPU and RAM limits and installs Go and, if needed, CMake under
`/workspace/llm-inference/.tools`. Everything the runs write stays under `/workspace/llm-inference`.

## Step 7a: the pilot (both GPUs)

```sh
tmux new -d -s pilot 'cd /workspace/llm-inference && source .tools/env.sh && python3 bench/scale_cuda.py pilot 2>&1 | tee /workspace/pilot-console.log'
tmux attach -t pilot      # detach: Ctrl-b d
```

Results: `/workspace/llm-inference/artifacts/scale-cuda-pilot/` (`pilot_verdict.json`). Pass rule as
fixed on 2026-12-22 (`bench/scale_cuda.py`, `pilot_verdict`): 0 adapter-vs-direct integration
failures, all runs ok with 0 failed requests (now 4 cells x 3 reps = 12 runs), ours 2-worker tok/s
>= 1.7x 1-worker (median of the reps), each client process and the gateway < 70% of one core,
within 60 minutes. Expected time: about 8 minutes of setup stages plus 12 runs x 2 min, about 32 min.

## Step 7c: the 2gpu matrix (only after a pilot PASS and the user's OK)

```sh
tmux new -d -s full 'cd /workspace/llm-inference && source .tools/env.sh && python3 bench/scale_cuda.py all --mode 2gpu 2>&1 | tee /workspace/full-console.log'
```

It adopts the pilot's calibration and its 12 runs, which are phase 1 (scaling); it checks the same
hostname, GPU model, calibration flags, 60 s and trace size. It then runs phase 2 (load, 12 runs) and
phase 3 (routing, 18 runs) in that order, and stops before any run that would cross the 16
GPU-hour guard. Results: `artifacts/scale-cuda-2gpu/` (`summary.md`, `runs.jsonl`). Copy results
every 20 minutes (Step 8).

## Step 7b (only on a 1-GPU pod): CUDA smoke test, not a pilot pass

Build, model and the exact validation stage the pilot uses (`validate` runs `serving_validation`
on GPU 0 with `p02-heldout.json 99 0 32 128 0 4`):

```sh
tmux new -s smoke
cd /workspace/llm-inference && source .tools/env.sh
python3 bench/scale_cuda.py build 2>&1 | tee /workspace/smoke-build.log
M=models/smollm2-1.7b-instruct-q4_k_m.gguf; mkdir -p models
curl -fL -o $M 'https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF/resolve/2d4a76a30b4af41ecd395c35725ac11688d4cfe4/smollm2-1.7b-instruct-q4_k_m.gguf'
echo "decd2598bc2c8ed08c19adc3c8fdd461ee19ed5708679d1c54ef54a5a30d4f33  $M" | sha256sum -c -
python3 bench/scale_cuda.py validate 2>&1 | tee /workspace/smoke-validate.log   # -> artifacts/scale-cuda/validate/
```

If validation reports integration failures, run the same command once more into a separate
file. **The first result stands**; the rerun only shows whether the failures repeat:

```sh
CUDA_VISIBLE_DEVICES=0 build-cuda/serving_validation $M tests/fixtures/p02-heldout.json 99 0 32 128 0 4 \
  > artifacts/scale-cuda/validate-rerun.jsonl 2> artifacts/scale-cuda/validate-rerun.stderr; echo "exit $?"
```

Short one-worker run through the gateway (same worker and gateway flags as the matrix; Case B
trace, 40 requests, concurrency 8):

```sh
S=artifacts/cuda-smoke; mkdir -p $S; FP="$(sha256sum $M | cut -d' ' -f1):smollm-chat-v1"
CUDA_VISIBLE_DEVICES=0 nohup build-cuda/worker --backend llama --model $M --fingerprint "$FP" --port 9201 \
  --slots 8 --context 2048 --budget 128 --chunk 32 --retained 4 --gpu-layers 99 > $S/worker.log 2>&1 &
until curl -sf 127.0.0.1:9201/readyz >/dev/null; do sleep 1; done
nohup build-cuda/gateway -listen 127.0.0.1:8180 -workers http://127.0.0.1:9201 -policy least-loaded \
  -fingerprint "$FP" -serving-config c32-b128-w0 -worker-slots 8 -tenant-limit 8 > $S/gateway.log 2>&1 &
until curl -sf 127.0.0.1:8180/readyz >/dev/null; do sleep 1; done
python3 -c "import sys, json; sys.path.insert(0, 'bench'); import p1_workloads as w
for r in w.make_trace(40, seed=900, popularity='zipf', kind='plain', groups=24, shared_words=745, unique_words=40, tenant_mode='group'): print(json.dumps(r))" > $S/trace.jsonl
python3 bench/run.py --url http://127.0.0.1:8180 --trace $S/trace.jsonl --concurrency 8 --timeout-ms 120000 \
  --warmup 0 --output $S/run --backend llama-cuda-smoke --policy least-loaded 2>&1 | tee $S/run-console.log
pkill -f build-cuda/gateway; pkill -f build-cuda/worker
```

Report it as "CUDA smoke test": validation result, requests ok / 40, tok/s, TTFT. No scaling claim.

## Step 8-10: results at each checkpoint, then stop the pod

On the Mac (copies results, logs and any script fix; run at every checkpoint of Step 4):

```sh
mkdir -p artifacts/runpod-$(date +%Y%m%d)
ssh -p "$PORT" -i "$KEY" "$POD" 'cd /workspace && tar czf - --exclude="*/traces/*" *.log llm-inference/artifacts llm-inference/bench llm-inference/scripts' \
  | tar xzf - -C artifacts/runpod-$(date +%Y%m%d)
```

During the matrix, repeat it every 20 minutes from a second Mac terminal (stop with Ctrl-C):

```sh
while sleep 1200; do ssh -p "$PORT" -i "$KEY" "$POD" 'cd /workspace && tar czf - --exclude="*/traces/*" *.log llm-inference/artifacts' \
  | tar xzf - -C artifacts/runpod-$(date +%Y%m%d) && date "+copied %H:%M"; done
```

Check that the copied JSON files parse and the logs open. Then say **"STOP THE POD NOW"**; the user
stops the pod from the console and confirms its status is Stopped. **Do not delete it** until the
user says so. A stopped pod still bills its `/workspace` volume until deleted.

## Afterwards, on the Mac

Commit any script fixes on the branch. Rerun `python3 -m unittest discover -s tests/unit`, the
integration tests and the Metal dry run (`python3 bench/scale_cuda.py pilot --dry-run`).

## Time and cost: one 2-GPU pod, pilot then 2gpu mode

| Phase | Runs | Time | Elapsed |
|---|---|---|---|
| Connect, copy bundle, setup, model download | — | ~10 min | 0:10 |
| Pilot: preflight, build, validate, calibrate | — | ~8 min | 0:18 |
| Pilot runs (= phase 1, scaling) | 12 | 24 min | 0:42 |
| Copy to the Mac, user's OK | — | ~5 min | 0:47 |
| 2gpu: preflight, incremental build, validate | — | ~9 min | 0:56 |
| Phase 2, load | 12 | 24 min | 1:20 |
| Phase 3, routing | 18 | 36 min | 1:56 |
| Final copy, margin | — | ~10 min | **≈ 2:06** |

42 runs, 30 of them new after the pilot. Hard deadline: start + 2 h 45 min ("STOP THE POD NOW" at
2:30 at the latest). Cost = card price × hours: at the 2026-12-23 RTX 4090 rate ($1.80/h for 2 GPUs),
≈ $3.80 for 2.1 h and at most $4.95 at the hard deadline, plus the volume disk. If the pilot fails,
stop after it: ≈ 45 min, ≈ $1.35. To fit 2 h, drop phase 3 at 4 per worker (the last 9 runs, −18 min).

## Later: one 4-GPU pod, pilot then full matrix

Console settings as above but **4x** GPUs, **>= 32 vCPUs and >= 64 GB RAM** (the full-run preflight
checks 64 GB). Command: `scale_cuda.py all` (no `--mode`).

From `scale_cuda.py estimate` with the new settings (per run: 50 s start/stop overhead + 60 s load +
10 s drain = 2 min) and the 2026-12-23 pod timings (setup under 1 min, pilot stages before the runs about
6–8 min):

| Phase | Runs | Time |
|---|---|---|
| Connect, copy bundle, setup, model download | — | ~10 min |
| Pilot: preflight, build, validate, calibrate | — | ~8 min |
| Pilot runs (Case B, 1 vs 2 workers, ours + llama-server, 3 reps) | 12 | 24 min |
| Full matrix: estimate, preflight, incremental build, validate (calibration adopted) | — | ~9 min |
| Full matrix runs (B: 72, A: 12; 3 reps) | 84 | 2.8 h |
| Copies and margin | — | ~15 min |
| **Total** | 96 | **≈ 3.9 h** (pilot alone ≈ 45 min including setup) |

GPU-hours (all 4 GPUs billed throughout): ≈ 15.6 for everything. The script's guard counts the pilot
(≈ 2.1 GPU-h from its preflight) plus the matrix (4 × 2.95 h ≈ 11.8 GPU-h) = 13.9 of 16.

Cost = card price per hour × hours. At the 2026-12-23 RTX 4090 rate ($1.80/h for 2 GPUs, so ≈ $3.60/h for
4): about **$14 for 3.9 h**, **$16.20 at a 4.5 h hard deadline**, plus the volume disk. For L4 or
another GPU, use the card's price. If the pilot fails, stop after it: about 45 min, ≈ $2.70 at the
4090 rate.
