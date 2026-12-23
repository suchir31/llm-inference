# GPU runbook (prepared 2026-12-22; nothing rented)

Step-by-step AWS commands (launch, timer, pilot, copy back, cleanup): [GPU_PILOT_RUNBOOK.md](GPU_PILOT_RUNBOOK.md).

Everything below needs the user's approval before any money is spent. Never push; the code
travels as a local bundle.

## Machine

**AWS EC2 `g6.12xlarge`** (on-demand, a US region such as us-east-1): 4x NVIDIA L4 (24 GB each),
48 vCPUs, 192 GiB RAM. About $4.60/hour on-demand in us-east-1 (third-party price trackers,
December 2026; check the AWS pricing page before launching). Image: an Ubuntu 22.04/24.04
image with the NVIDIA driver and CUDA 12 toolkit (for example the AWS Deep Learning Base GPU
AMI). Disk: >= 100 GB gp3.

Why: same GPU model for pilot and full run (the routing calibration requires it), meets every
requirement below, no 2-GPU L4 size exists on AWS, so the pilot uses 2 of the 4 GPUs on the
same host and the full run follows without rebuilding or moving files.

Requirements (any provider): >= 4 identical NVIDIA GPUs with >= 16 GB each (1.7B Q4 weights
~1 GiB + 4.5 GiB reserved KV for our worker; llama-server ~3 GiB KV), CUDA 12, Linux x86_64 or
arm64, **>= 64 GB system RAM** (llama-server may hold 8 GiB of prompt cache per server),
>= 24 vCPUs.

## Steps

On this Mac:

```sh
scripts/make_gpu_bundle.sh                     # dist/llm-inference-gpu-<commit>.tar.gz (~42 MB)
scp dist/llm-inference-gpu-*.tar.gz ubuntu@HOST:
```

On the host (one command each):

```sh
tar xzf llm-inference-gpu-*.tar.gz && cd llm-inference
scripts/setup_cuda_host.sh pilot               # setup + 2-GPU pilot (<= 60 min), prints PASS/FAIL
source .tools/env.sh
python3 bench/scale_cuda.py all                # only after the pilot PASSES and the user approves
```

Then copy the results back and stop the instance:

```sh
scp -r ubuntu@HOST:llm-inference/artifacts/scale-cuda* artifacts/
```

## What each step does and its stop rules

| Step | Stop rule |
|---|---|
| `setup_cuda_host.sh` | bundle checksums, Linux, `nvidia-smi`, `nvcc`, CMake >= 3.24, Go 1.24.1 (SHA-256 from go.dev) |
| preflight | GPU count (pilot 2, full 4), RAM (pilot 32 GB, full 64 GB), model SHA-256 |
| build | CUDA builds for the local GPU architecture (`CMAKE_CUDA_ARCHITECTURES=native`) |
| validate | **hard gate:** 0 adapter-vs-direct failures at R = 4 (margin, flips, trajectories reported only) |
| calibrate | one worker, once: `-prefill-rate`, `-load-penalty`; the full run adopts the pilot's values (same GPU model required) |
| pilot verdict | PASS = 0 correctness failures, ours 2-worker tok/s >= 1.7x 1-worker (median of 3 reps), each client process and the gateway < 70% of one core, <= 60 min |
| every run | 60 s of steady load, 3 reps; client in ceil(concurrency/4) processes; CPU from `/proc/<pid>/stat` over the load period ([settings, 2026-12-23](GPU_PILOT_RTX4090_20261223.md)) |
| run | stops before passing 16 GPU-hours, counting the pilot on the same host |

## Cost

With the 2026-12-23 measurement settings: pilot ≈ 32 min on the 4-GPU host (12 runs of 2 min plus
setup stages). Full run after it: 84 runs, 2.8 h + 0.15 h setup. Total ≈ 3.9 h including bundle
setup and copies, ≈ 15.6 GPU-hours billed; the guard (pilot + full) counts ≈ 13.9 of 16. 

**2-GPU session (planned 2026-12-23):** pilot, then `scale_cuda.py all --mode 2gpu` (42 runs; the
pilot's 12 adopted), ≈ 2 h 06 min, hard deadline start + 2 h 45 min:
[GPU_2GPU_PLAN.md](GPU_2GPU_PLAN.md), [GPU_PILOT_RUNBOOK_RUNPOD.md](GPU_PILOT_RUNBOOK_RUNPOD.md).
