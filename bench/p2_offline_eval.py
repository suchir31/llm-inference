#!/usr/bin/env python3
"""P2 offline evaluation: replay recorded P1 requests through a Python mirror of the
gateway ttft-aware estimator (gateway/internal/routing/ttft.go constants) and
measure online TTFT prediction error. Predict before observe, in send order.

Limits (stated in output): client records carry no worker identity or decision-time
worker state. Single-worker cells are evaluated exactly; three-worker cells use
pool-level in-flight/3 as active count and are labeled approximate. Worker-reported
queue_ms arrives only at completion, so the replay uses 0 at decision time (as the
live router would see a fresh worker) and the recorded value only for learning.
Offline replay cannot show live routing gains.
"""
import json, pathlib, statistics

ROOT = pathlib.Path(__file__).resolve().parents[1]
import os
RUNS = os.environ.get('P1_RUNS', 'artifacts/phase2-p1/runs')
TAG = os.environ.get('P2_TAG', 'offline-eval')
ALPHA, MIN_SAMPLES, PRIOR, PRIOR_DECODE, K, MAX_MARGIN = .2, 8, .5, 2.0, 1.0, 250.0
BUCKETS = (64, 256, 1024)


def bucket(n): return next((i for i, b in enumerate(BUCKETS) if n <= b), len(BUCKETS))


class Est:
    def __init__(s): s.rate = [PRIOR]*4; s.n = [0]*4; s.err = 0; s.errn = 0; s.base = 0; s.basen = 0
    def r(s, u): b = bucket(u); return PRIOR if s.n[b] < MIN_SAMPLES else s.rate[b]
    def predict(s, u, active):
        # point estimate; the margin is a routing risk penalty only, never fed back
        return s.base + u*s.r(u) + active*PRIOR_DECODE
    def observe(s, pred, u, active, ttft, queue):
        e = abs(pred-ttft); s.err = e if s.errn == 0 else s.err+ALPHA*(e-s.err); s.errn += 1
        resid = ttft-queue-active*PRIOR_DECODE-u*s.r(u)  # fixed per-request overhead (intercept)
        s.base = max(0, resid) if s.basen == 0 else max(0, s.base+ALPHA*(resid-s.base)); s.basen += 1
        if u >= 1:
            b = bucket(u); x = min(PRIOR*4, max(PRIOR/4, max(0, ttft-queue-active*PRIOR_DECODE-s.base)/u))
            s.rate[b] = x if s.n[b] == 0 else s.rate[b]+ALPHA*(x-s.rate[b]); s.n[b] += 1


def pct(v, p): v = sorted(v); return v[min(len(v)-1, int(p*len(v)))]


def replay(path, workers):
    rows = [json.loads(l) for l in path.read_text().splitlines() if l.strip()]
    rows = [r for r in rows if r.get('success') and r.get('ttft_ms') is not None and r.get('send_time') is not None]
    rows.sort(key=lambda r: r['send_time']); est = Est(); errs = []; base = []; hist = []
    for r in rows:
        t = r['send_time']; active = sum(1 for o in rows if o['send_time'] < t < o['send_time']+o['latency_ms']/1000)/workers
        u = max(1, r['prompt_tokens']-(r.get('reused_tokens') or 0))
        p = est.predict(u, active); errs.append(abs(p-r['ttft_ms']))
        if hist: base.append(abs(statistics.median(hist)-r['ttft_ms']))  # naive: running median
        hist.append(r['ttft_ms']); est.observe(p, u, active, r['ttft_ms'], r.get('queue_ms') or 0)
    return errs[MIN_SAMPLES*2:], base[MIN_SAMPLES*2:]


if __name__ == '__main__':
    out = {}
    single = {'sequential': 1, 'ours-one': 1}; triple = {'round-robin': 3, 'least-loaded': 3, 'prefix-only': 3, 'prefix-load': 3}
    for stage in ('primary', 'workloads'):
        base_dir = ROOT/RUNS/stage
        if not (base_dir/'cells.jsonl').exists(): continue
        latest = {}
        for l in (base_dir/'cells.jsonl').read_text().splitlines():
            if l.strip(): r = json.loads(l); latest[r['name']] = r
        for r in latest.values():
            t = r['cell']['target']
            if r['status'] != 'ok' or not r.get('host_valid') or t not in {**single, **triple}: continue
            e, b = replay(base_dir/r['name']/'run/requests.jsonl', {**single, **triple}[t])
            key = f"{stage}/{t}/{r['cell'].get('kind','plain')}"+('' if t in single else ' (approx)')
            out.setdefault(key, [[], []]); out[key][0] += e; out[key][1] += b
    res = {k: dict(n=len(e), mae=statistics.mean(e), p50=pct(e, .5), p95=pct(e, .95), p99=pct(e, .99),
                   naive_mae=statistics.mean(b)) for k, (e, b) in sorted(out.items()) if e}
    (ROOT/'artifacts/phase2-p2').mkdir(exist_ok=True)
    (ROOT/f'artifacts/phase2-p2/{TAG}.json').write_text(json.dumps(res, indent=2))
    print(f"{'cell':45} {'n':>6} {'MAE':>7} {'p50':>7} {'p95':>7} {'p99':>7} {'naive MAE':>9}")
    for k, v in res.items():
        print(f"{k:45} {v['n']:6} {v['mae']:7.1f} {v['p50']:7.1f} {v['p95']:7.1f} {v['p99']:7.1f} {v['naive_mae']:9.1f}")
