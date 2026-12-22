#!/usr/bin/env python3
"""P3 benchmark: chunk/budget configurations on our Metal workers (fixed workload, cold cache).

Configs (chunk/budget, policy): 32/128 legacy, 128/128 legacy, 128/136 whole-chunks.
Each run: host gate (as P1) -> cluster start -> measured bench/run.py -> stop -> cool-down.
Cells rotate configuration order per repetition. Output: artifacts/phase2-p3/bench/.
"""
import argparse, json, pathlib, statistics, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'bench'))
import p1_host, p1_workloads  # noqa: E402

PY = sys.executable
CONFIGS = [('32-128-old', 32, 128, 'off'), ('128-128-old', 128, 128, 'off'), ('128-136-new', 128, 136, 'on')]


def sh(args, **kw):
    return subprocess.run(args, cwd=ROOT, **kw)


def gate(workers, retries, wait):
    for i in range(retries+1):
        reasons = p1_host.invalid_reasons(p1_host.snapshot(), workers=workers)
        if not reasons: return []
        if i < retries: time.sleep(wait)
    return reasons


def pct(xs, q):
    xs = sorted(xs); return xs[min(len(xs)-1, int(q*len(xs)))] if xs else None


def run_one(name, chunk, budget, whole, workers, length, rep, a, out):
    d = out/f'r{rep}-{length}-w{workers}-{name}'; d.mkdir(parents=True, exist_ok=True)
    rec = dict(name=d.name, config=name, chunk=chunk, budget=budget, whole_chunks=whole, workers=workers,
               length=length, rep=rep)
    reasons = gate(workers, a.gate_retries, a.gate_wait_s)
    if reasons:
        rec.update(status='skipped_host_invalid', reasons=reasons); return rec
    trace = d/'trace.jsonl'
    rows = p1_workloads.make_trace(a.requests, 42+rep, 0.0, length, 'uniform', 'plain')
    trace.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    sh([PY, 'scripts/cluster.py', 'start', '--build', 'build-metal', '--backend', 'llama', '--workers', str(workers),
        '--gpu-layers', '99', '--policy', 'least-loaded', '--chunk', str(chunk), '--budget', str(budget),
        '--whole-chunks', whole], check=True, capture_output=True)
    try:
        st = json.loads(sh(['curl', '-sf', 'http://127.0.0.1:9001/healthz'], capture_output=True, text=True).stdout)
        rec['worker_status_config'] = {k: st.get(k) for k in ('chunk', 'budget', 'whole_chunks')}
        p = sh([PY, 'bench/run.py', '--url', 'http://127.0.0.1:8080', '--trace', str(trace), '--concurrency',
                str(a.concurrency), '--timeout-ms', '60000', '--warmup', '0', '--state', '.run/cluster.json',
                '--policy', name, '--backend', 'worker-metal', '--output', str(d/'run'), '--host-gate',
                '--host-workers', str(workers)], capture_output=True, text=True)
        if p.returncode:
            (d/'stderr.txt').write_text(p.stderr); rec['status'] = f'run_failed:{p.returncode}'; return rec
        s = json.loads((d/'run/summary.json').read_text())
        rs = [json.loads(l) for l in (d/'run/requests.jsonl').read_text().splitlines() if l.strip()]
        ok = [r for r in rs if r.get('success')]
        ttft = [r['ttft_ms'] for r in ok if r.get('ttft_ms') is not None]
        tpot = [r['tpot_ms'] for r in ok if r.get('tpot_ms') is not None]
        rec.update(status='ok', host_valid=bool(s.get('host_valid')), host_invalid_reasons=s.get('host_invalid_reasons'),
                   successes=len(ok), requests=len(rs), prompt_tokens_p50=pct([r['prompt_tokens'] for r in ok], .5),
                   ttft_p50=pct(ttft, .5), ttft_p95=pct(ttft, .95), tpot_p50=pct(tpot, .5), tpot_p95=pct(tpot, .95),
                   output_tok_s=s.get('output_tokens_per_s'), requests_per_s=s.get('requests_per_s'))
        return rec
    finally:
        sh([PY, 'scripts/cluster.py', 'stop'], capture_output=True); time.sleep(2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--reps', type=int, default=3)
    p.add_argument('--requests', type=int, default=120)
    p.add_argument('--concurrency', type=int, default=4)
    p.add_argument('--lengths', default='medium,long')
    p.add_argument('--workers', default='1,3')
    p.add_argument('--cooldown-s', type=float, default=45)
    p.add_argument('--gate-retries', type=int, default=20)
    p.add_argument('--gate-wait-s', type=float, default=20)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args()
    out = ROOT/'artifacts/phase2-p3/bench'; out.mkdir(parents=True, exist_ok=True)
    log = out/'runs.jsonl'
    done = set()
    if a.resume and log.exists():
        done = {json.loads(l)['name'] for l in log.read_text().splitlines()
                if l.strip() and json.loads(l).get('status') == 'ok' and json.loads(l).get('host_valid')}
    with log.open('a') as f:
        for rep in range(a.reps):
            for length in a.lengths.split(','):
                for workers in map(int, a.workers.split(',')):
                    order = CONFIGS[rep % 3:] + CONFIGS[:rep % 3]  # rotate configuration order
                    for name, chunk, budget, whole in order:
                        if f'r{rep}-{length}-w{workers}-{name}' in done: continue
                        time.sleep(a.cooldown_s)
                        r = run_one(name, chunk, budget, whole, workers, length, rep, a, out)
                        f.write(json.dumps(r)+'\n'); f.flush()
                        print(r['name'], r['status'], r.get('host_valid'), r.get('ttft_p50'), r.get('tpot_p50'),
                              r.get('output_tok_s'), flush=True)
    summarize(log)


def summarize(log):
    rs = [json.loads(l) for l in log.read_text().splitlines() if l.strip()]
    last = {}
    for r in rs:
        if r.get('status') == 'ok' and r.get('host_valid'): last[r['name']] = r
    groups = {}
    for r in last.values(): groups.setdefault((r['length'], r['workers'], r['config']), []).append(r)
    lines = ['| prompt | workers | chunk/budget | n | prompt tok | TTFT p50 | TTFT p95 | TPOT p50 | TPOT p95 | output tok/s |',
             '|---|---|---|---|---|---|---|---|---|---|']
    med = lambda g, k: statistics.median(x[k] for x in g)
    for key in sorted(groups, key=lambda k: (k[0] != 'medium', k[1], [c[0] for c in CONFIGS].index(k[2]))):
        g = groups[key]
        lines.append(f"| {key[0]} | {key[1]} | {key[2]} | {len(g)} | {med(g,'prompt_tokens_p50'):.0f} | {med(g,'ttft_p50'):.1f} | "
                     f"{med(g,'ttft_p95'):.1f} | {med(g,'tpot_p50'):.2f} | {med(g,'tpot_p95'):.2f} | {med(g,'output_tok_s'):.0f} |")
    text = '\n'.join(lines)
    (log.parent/'summary.md').write_text(text+'\n\nMedians across valid repetitions of per-run percentiles. Cold cache, overlap 0, '
                                         'concurrency 4, least-loaded routing.\n')
    print(text)


if __name__ == '__main__':
    main()
