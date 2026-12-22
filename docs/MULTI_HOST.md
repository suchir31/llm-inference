# Multi-host configuration (P6)

**Status: configuration documented and tested on one host only.** No second machine
was available. Multi-host operation was **not executed**; nothing below is a measured result.

## Topology

```
clients ──> gateway (host G, :8080) ──HTTP──> worker A (host A, :9001)
                                       ├────> worker B (host B, :9001)
                                       └────> worker C (host C, :9001)
```

Workers are independent processes with their own model copy and KV cache. The gateway
holds membership, routing state and admission; it never shares KV between hosts.

## Worker (each host)

```
build-metal/worker --backend llama --model models/model.gguf \
  --fingerprint "$(python3 -c 'import json;print(json.load(open("dependencies.json"))["model"]["fingerprint"])')" \
  --bind <private-interface-ip> --port 9001 --gpu-layers 99 \
  --slots 8 --context 2048 --chunk <C> --budget <B> --whole-chunks <on|off>
```

- Every worker must use the **same model file** (the fingerprint is the model checksum)
  and the **same serving configuration** (chunk, budget, whole-chunks): different
  configurations are not numerically equivalent (P3). Start the gateway with
  `-serving-config c<C>-b<B>-w<0|1>` so mismatched workers are ineligible.
- `--bind` defaults to loopback. The worker has **no authentication or TLS**: bind only
  to a private interface, and restrict it with a host firewall to the gateway's address.

## Gateway

```
build-metal/gateway -listen 127.0.0.1:8080 -policy prefix-load \
  -fingerprint <model fingerprint> -serving-config c<C>-b<B>-w<0|1> \
  -workers-file /etc/llm-cluster/workers.txt
```

`workers.txt` holds one `http://host:port` per line. It is re-read every second; an
invalid file keeps the last good set (P4). Removing a line drains that worker for new
requests; in-flight streams finish. Re-added workers are probed before use.

## Network assumptions not tested

- Cross-host latency: the gateway's status TTL (3 s) and probe timeout (500 ms) were
  tuned on loopback.
- Packet loss or partitions: covered only by local process kills (P4 fault tests).
- Clock skew: not relevant to routing (no cross-host timestamps are compared).

## Local tests that cover this configuration

- P4 real-worker fault tests (`bench/p4_real_faults.py`): membership file add, remove,
  invalid file, kill and restart, generation fencing; 6/6 pass.
- Gateway unit tests: `TestServingConfigMismatchIneligible`, membership tests.
- P6 soak (`bench/p6_soak.py`): three workers on one host under sustained load.
