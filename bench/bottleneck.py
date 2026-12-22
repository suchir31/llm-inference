#!/usr/bin/env python3
"""Free gateway/client bottleneck test (2026-12-22): fake workers that stream at a fixed rate.

Fake backend, one decode token per active sequence per scheduler step; `--tick-ms T` sleeps
T ms after each step, so 8 active sequences emit 8000/T tok/s per worker:
200 tok/s -> T=40, 500 -> T=16, 1000 -> T=8. Prefill is one step (chunk 1024, budget 2048).
Through the real gateway (least-loaded) and bench/run.py; 8 concurrent requests per worker,
128 output tokens per request, 16 tenants (avoids the per-tenant cap of 8).

Per cell: total tok/s, % of ideal (W x 8000/T), worker step period (from batches_total),
TTFT p50/p95 and added TTFT (p50 minus 1.5 measured steps: half a step of alignment
plus the prefill step that emits the first token), CPU % of client, gateway, workers.
PASS rule (fixed by the user before running): 4 workers >= 90% of ideal at 500 tok/s per worker.
"""
import json, pathlib, re, statistics, subprocess, sys, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'bench'))
import p1_workloads  # noqa: E402

PY = sys.executable
OUT = ROOT/'artifacts/bottleneck'


def cputime(pid):
    t = subprocess.run(['ps', '-o', 'cputime=', '-p', str(pid)], capture_output=True, text=True).stdout.strip()
    if not t: return 0.0
    parts = [float(x) for x in t.replace('-', ':').split(':')]
    s = 0.0
    for x in parts: s = s*60 + x
    return s


def metric(port, name):
    try:
        txt = urllib.request.urlopen(f'http://127.0.0.1:{port}/metrics', timeout=2).read().decode()
        return int(re.search(rf'^cluster_worker_{name} (\d+)', txt, re.M).group(1))
    except Exception:  # noqa: BLE001
        return 0


def pct(xs, q):
    xs = sorted(xs); return xs[min(len(xs)-1, int(q*len(xs)))] if xs else None


def cell(w, rate):
    tick = 8000 // rate; ideal = w*8000/tick; conc = 8*w
    d = OUT/f'w{w}-r{rate}'; d.mkdir(parents=True, exist_ok=True)
    n = max(64, int(ideal*15/128))  # about 15 s of ideal streaming
    rows = p1_workloads.make_trace(n, 5, 0.0, 'short', 'uniform', 'plain', tenants=16)
    for r in rows: r['max_tokens'] = 128
    (d/'trace.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    subprocess.run([PY, 'scripts/cluster.py', 'start', '--build', 'build', '--backend', 'fake', '--workers', str(w),
                    '--policy', 'least-loaded', '--tick-ms', str(tick), '--chunk', '1024', '--budget', '2048'],
                   cwd=ROOT, check=True, capture_output=True)
    try:
        st = json.loads((ROOT/'.run/cluster.json').read_text())
        pids = {p['name']: p['pid'] for p in st['processes']}
        ports = [9001+i for i in range(w)]
        c0 = {k: cputime(v) for k, v in pids.items()}; b0 = [metric(p, 'batches_total') for p in ports]
        t0 = time.time()
        p = subprocess.run(['/usr/bin/time', '-p', PY, 'bench/run.py', '--url', 'http://127.0.0.1:8080', '--trace',
                            str(d/'trace.jsonl'), '--concurrency', str(conc), '--warmup', '0', '--timeout-ms', '60000',
                            '--policy', 'least-loaded', '--backend', 'fake-paced', '--output', str(d/'run')],
                           cwd=ROOT, capture_output=True, text=True)
        el = time.time()-t0
        c1 = {k: cputime(v) for k, v in pids.items()}; b1 = [metric(p, 'batches_total') for p in ports]
        tm = dict(re.findall(r'^(real|user|sys)\s+([\d.]+)', p.stderr, re.M))
        s = json.loads((d/'run/summary.json').read_text())
        rs = [json.loads(l) for l in (d/'run/requests.jsonl').read_text().splitlines() if l.strip()]
        ok = [r for r in rs if r.get('success')]; ttft = [r['ttft_ms'] for r in ok]
        busy = s['elapsed_s']
        steps = [(b1[i]-b0[i]) for i in range(w)]
        step_ms = statistics.median(el*1000/x for x in steps if x) if any(steps) else None
        res = dict(workers=w, rate_per_worker=rate, tick_ms=tick, concurrency=conc, requests=len(rs), successes=len(ok),
                   rejection_rate=s.get('rejection_rate'), ideal_tok_s=ideal, tok_s=s['output_tokens_per_s'],
                   pct_ideal=100*s['output_tokens_per_s']/ideal, step_ms=step_ms,
                   worker_ceiling_tok_s=w*8000/step_ms if step_ms else None,
                   ttft_p50=pct(ttft, .5), ttft_p95=pct(ttft, .95),
                   added_ttft_p50=pct(ttft, .5)-1.5*step_ms if step_ms else None,
                   cpu_client_pct=100*(float(tm.get('user', 0))+float(tm.get('sys', 0)))/float(tm.get('real', busy) or busy),
                   cpu_gateway_pct=100*(c1['gateway']-c0['gateway'])/el,
                   cpu_workers_pct=100*sum(c1[k]-c0[k] for k in c1 if k.startswith('worker'))/el,
                   gateway_active_cap=24)
        return res
    finally:
        subprocess.run([PY, 'scripts/cluster.py', 'stop'], cwd=ROOT, capture_output=True); time.sleep(1)


def main():
    OUT.mkdir(parents=True, exist_ok=True); res = []
    for w in (1, 2, 4):
        for rate in (200, 500, 1000):
            r = cell(w, rate); res.append(r)
            print(json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in r.items()}), flush=True)
    (OUT/'results.json').write_text(json.dumps(res, indent=1))
    lines = ['| workers | tok/s per worker | conc. | total tok/s | ideal | % ideal | worker step ms (ideal) | TTFT p50 | TTFT p95 | added TTFT p50 | CPU client | CPU gateway | CPU workers |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    for r in res:
        lines.append(f"| {r['workers']} | {r['rate_per_worker']} | {r['concurrency']} | {r['tok_s']:.0f} | {r['ideal_tok_s']:.0f} | "
                     f"{r['pct_ideal']:.1f}% | {r['step_ms']:.1f} ({r['tick_ms']}) | {r['ttft_p50']:.1f} | {r['ttft_p95']:.1f} | "
                     f"{r['added_ttft_p50']:.1f} | {r['cpu_client_pct']:.0f}% | {r['cpu_gateway_pct']:.0f}% | {r['cpu_workers_pct']:.0f}% |")
    p = next(r for r in res if r['workers'] == 4 and r['rate_per_worker'] == 500)
    verdict = 'PASS' if p['pct_ideal'] >= 90 else 'FAIL'
    text = '\n'.join(lines) + f"\n\nPASS rule: 4 workers >= 90% of ideal at 500 tok/s per worker -> {p['pct_ideal']:.1f}% -> **{verdict}**\n"
    (OUT/'summary.md').write_text(text); print(text)


if __name__ == '__main__':
    main()
