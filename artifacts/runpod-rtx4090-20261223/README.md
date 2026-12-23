# RTX 4090 pilot (RunPod, 2026-12-23) — label: "RTX 4090"

Hardware: RunPod Secure Cloud pod z2ucowyfm9xi31, 2x NVIDIA GeForce RTX 4090 24 GB (NOT L4),
driver 595.112.13, CUDA 13.2, container limits 35 vCPUs / 83 GB RAM (host shows 128 / 251 GiB).
Bundle llm-inference-gpu-096ea66.tar.gz (sha256 a7b15887...ab00), `bench/scale_cuda.py pilot`, unchanged.

Result: pilot verdict **FAIL** (client CPU 76.9% of one core in the 2-worker ours run; rule < 70%).
All other checks ok: 0 integration failures / 2,961 (validate), 4/4 runs ok, 800/800 requests,
ours scaling 1.88x (llama-server 2.25x), 11.1 min. Calibration measured here is RTX 4090 only and
must not be used for an L4 run (scale_cuda.py refuses a GPU-name mismatch).

Files: setup-console.log, pilot-console.log, pod-info.txt, pscost.txt (cost of the client's ps
sampling), llm-inference/artifacts/scale-cuda-pilot/ (preflight, build logs, validate, calibration,
runs, summary.md, pilot_verdict.json).
