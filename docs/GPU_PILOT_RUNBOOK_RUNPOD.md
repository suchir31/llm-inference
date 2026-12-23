# GPU pilot on RunPod (written 2026-12-23; not run)

Two steps on different days:

1. **Today: a small pod (1x or 2x L4) to find and fix problems.** Budget $5. With 2 GPUs: the
   2-GPU pilot, unchanged. With 1 GPU: a **CUDA smoke test** only (validation plus a short
   one-worker run). It is not a pilot pass and says nothing about scaling.
2. **Another day: one 4x L4 pod for the full matrix**, only with the user's OK.

The user creates, stops and deletes pods. Never push; the code travels as a local bundle. No
engine or gateway code, threshold or pass rule changes on the pod; if a setup or bench script
breaks, only that script is fixed, the diff is shown and recorded.

## Console settings (one pod, Secure Cloud, On-Demand)

| Setting | 2x L4 (pilot) | 1x L4 (smoke test) |
|---|---|---|
| Cloud / pricing | Secure Cloud, On-Demand (not Spot/interruptible) | same |
| GPU | 2x NVIDIA L4 24 GB | 1x NVIDIA L4 24 GB |
| Image (template) | a RunPod PyTorch image with the CUDA **devel** toolkit (`nvcc`), for example `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` | same |
| Container disk | 30 GB (system packages; wiped when the pod stops) | 30 GB |
| Volume disk, mounted at `/workspace` | 40 GB (code, builds ~5 GB, model 1.1 GB, results; kept when the pod stops) | 40 GB |
| Minimum vCPUs | 16 (2 workers x 4 threads, gateway, client, builds) | 8 |
| Minimum RAM | 32 GB available to the pod (pilot preflight checks it, container limit included) | 16 GB |
| Ports | TCP 22 only ("SSH over exposed TCP"); no HTTP ports | same |
| Environment variables | none | none |

The vCPU and RAM shown on the GPU card are what the pod gets. Check the hourly price on the card
before deploying: the whole step must stay under $5, and the auto-stop below caps run time at
150 minutes, so the card price must be at most about **$1.80/hour** (leaves room for disk).

**SSH over exposed TCP:** add your SSH public key under Settings -> SSH Public Keys before
deploying; in the template, keep TCP port 22 exposed. After the pod starts, Connect -> "SSH over
exposed TCP" shows a command like `ssh root@<IP> -p <PORT> -i ~/.ssh/id_ed25519`. Use that one,
not the proxied "basic SSH", because `scp` needs the direct TCP connection.

On the Mac, set once (bash or zsh):

```sh
cd ~/Documents/projects/llm-inference
POD='root@<IP>'; PORT=<PORT>; KEY=~/.ssh/id_ed25519
BUNDLE=dist/llm-inference-gpu-<commit>.tar.gz; shasum -a 256 "$BUNDLE"
```

## Step 4: auto-stop that survives disconnects

On the pod, first find the stop command this runpodctl version accepts and check that it can
reach the API (read-only), then arm the timer. If runpodctl is missing or cannot reach the API,
stop here and stop the pod from the console.

```sh
command -v runpodctl && runpodctl version; echo "pod: $RUNPOD_POD_ID"
runpodctl --help | sed -n 1,40p            # 'pod stop' (newer) or 'stop pod' (older)
runpodctl get pod "$RUNPOD_POD_ID" || runpodctl pod get "$RUNPOD_POD_ID"   # must print this pod
STOP='runpodctl stop pod'                  # or 'runpodctl pod stop', whichever --help lists
setsid nohup bash -c "sleep 150m; $STOP $RUNPOD_POD_ID" > /workspace/autostop.log 2>&1 < /dev/null &
echo $! > /workspace/autostop.pid; date -u > /workspace/autostop.armed
ps -o pid,etime,args -p "$(cat /workspace/autostop.pid)"   # must show 'sleep 150m' parent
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
```

Stop (and stop the pod) unless: GPUs are L4 with >= 16 GB each and the expected count, CUDA 12
toolkit present, vCPUs and RAM (container limits) at least the table's minimum, >= 20 GB free on
`/workspace`.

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

## Step 7a: 2 GPUs, the pilot, unchanged

```sh
tmux new -d -s pilot 'cd /workspace/llm-inference && source .tools/env.sh && python3 bench/scale_cuda.py pilot 2>&1 | tee /workspace/pilot-console.log'
tmux attach -t pilot      # detach: Ctrl-b d
```

Results: `/workspace/llm-inference/artifacts/scale-cuda-pilot/` (`pilot_verdict.json`). Pass rule as
fixed on 2026-12-22 (`bench/scale_cuda.py`, `pilot_verdict`): 0 adapter-vs-direct integration
failures, all 4 runs ok with 0 failed requests, ours 2-worker tok/s >= 1.7x 1-worker, client and
gateway each < 70% of one core, within 60 minutes.

## Step 7b: 1 GPU, CUDA smoke test (not a pilot pass)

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

## Step 8-10: results, then stop the pod

On the Mac (copies results, logs and any script fix):

```sh
mkdir -p artifacts/runpod-$(date +%Y%m%d)
ssh -p "$PORT" -i "$KEY" "$POD" 'cd /workspace && tar czf - *.log autostop.* llm-inference/artifacts llm-inference/bench llm-inference/scripts' \
  | tar xzf - -C artifacts/runpod-$(date +%Y%m%d)
```

Check that the copied JSON files parse and the logs open, then stop the pod from the console (or
`runpodctl stop pod <id>` from the pod) and confirm its status is Stopped. **Do not delete it**
until the user says so. A stopped pod still bills its `/workspace` volume until deleted.

## Afterwards, on the Mac

Commit any script fixes on the docs branch, rerun `python3 -m unittest discover -s tests/unit`,
the integration tests and the Metal dry run (`python3 bench/scale_cuda.py pilot --dry-run`), and
rebuild the bundle for the 4-GPU pod.

## 4x L4 pod (another day, with the user's OK)

Same settings with 4x L4, **>= 32 vCPUs and >= 64 GB RAM** (preflight checks 64 GB, container limit
included), volume 60 GB. Run the pilot first on 2 of the 4 GPUs (`scale_cuda.py pilot`), then
`scale_cuda.py all` only after its PASS and the user's OK; set the auto-stop to cover about 4 hours
(the script's 16 GPU-hour guard is 4 hours on 4 GPUs).
