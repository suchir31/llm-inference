# Failure model

A request receives at most two generation attempts on distinct workers, and only while no response bytes have reached the client. Buffered non-streaming work can be retried in full. Closing an old upstream response cancels its worker stream where possible. Tokenizer lookup independently permits two compatible workers. No request is retried after the first streaming content write.

A worker crash destroys its KV state. A replacement advertises a fresh generation and must load/warm its backend before readiness. A generation mismatch in response headers is rejected. Three failed one-second probes remove the worker; a six-second health lease bounds stale availability if probes stop. New requests may succeed on surviving workers before failure detection, using the one permitted retry. There is no transparent continuation of interrupted streams.

SIGTERM stops worker admission, drains up to five seconds, then cancels all remaining sequences. The gateway stops accepting connections and allows five seconds for HTTP handlers. A slow output client has a two-second write deadline and a bounded worker event queue. Deadlines and cancellation are checked each scheduler iteration. The backend compute call is not preempted.

A nonzero llama decode result quarantines the execution context, marks the worker unready, and fails active requests. Fake/reference injection tests verify cleanup. Real GPU faults/partial execution have not been induced on hardware. Conservative reservations avoid expected KV exhaustion at the supported context bounds; explicit reference cache-exhaustion tests verify pinned blocks cannot be evicted.

The three-process single-Mac experiment demonstrates process failure and recovery only. It does not prove host, network-partition, power, storage or regional availability. No KV replication or etcd dependency exists. Cold replacement may be slow and loses locality.

Reproduce:

```sh
python3 bench/failure.py
python3 -m unittest discover -s tests/integration -v
(cd gateway && go test -race ./...)
```

`bench/results/failure/timeline.json` records the actual kill and observable responses. The trace polls the per-worker healthy metric every 50 ms, measuring detection and restoration with that observation granularity. Process-launcher overhead is included between kill issuance and interruption.
