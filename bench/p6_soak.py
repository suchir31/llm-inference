#!/usr/bin/env python3
"""P6 configurable soak: 3 Metal workers + gateway under steady mixed open-loop load.

Each window runs bench/run.py (open-loop, Poisson) on a fresh mixed trace, then samples
process RSS, gateway /metrics, worker /healthz, swap and thermal state. Optional periodic
fault: restart one worker every --fault-every windows (requests in flight on it may fail;
they are counted separately). Output: artifacts/phase2-p6/soak-<tag>/.

Acceptance, checked by --check on the windows file:
  * no failed requests outside fault windows;
  * after a 2-window warm-up, worker and gateway RSS growth <= 10% (least-squares slope
    over the remaining windows extrapolated across the run);
  * at the end, gateway active = queued = 0 and every worker active = queued = 0;
  * TTFT p50 drift between first and last third <= 25% (thermal state recorded alongside).
"""
import argparse, json, pathlib, subprocess, sys, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'bench'))
import p1_host, p1_workloads  # noqa: E402

PY = sys.executable
GW = 'http://127.0.0.1:8080'


def get(url, timeout=2):
    try:
        return urllib.request.urlopen(url, timeout=timeout).read().decode()
    except Exception as e:  # noqa: BLE001
        return f'ERROR {e}'


def rss_kib(pid):
    p = subprocess.run(['ps', '-o', 'rss=', '-p', str(pid)], capture_output=True, text=True)
    return int(p.stdout.strip() or 0)


def gauges(text):
    out = {}
    for line in text.splitlines():
        if line.startswith('cluster_gateway_') and '{' not in line:
            k, v = line.split(); out[k.replace('cluster_gateway_', '')] = float(v)
    return out


def sample(state):
    procs = {p['name']: p['pid'] for p in state['processes']}
    snap = p1_host.snapshot()
    workers = {}
    for i in range(1, 4):
        h = get(f'http://127.0.0.1:{9000+i}/healthz')
        try:
            j = json.loads(h); workers[f'worker{i}'] = {k: j.get(k) for k in ('active', 'queued', 'generation', 'ready')}
        except ValueError:
            workers[f'worker{i}'] = {'error': h[:80]}
    return dict(t=time.time(), rss_kib={n: rss_kib(p) for n, p in procs.items()}, gateway=gauges(get(GW+'/metrics')),
                workers=workers, swap_used_mib=snap.get('swap_used_mib'), thermal=snap.get('thermal_state'),
                memory_pressure=snap.get('pressure_level'))


def start(a):
    subprocess.run([PY, 'scripts/cluster.py', 'start', '--build', 'build-metal', '--backend', 'llama', '--workers', '3',
                    '--gpu-layers', '99', '--policy', 'prefix-load', '--chunk', str(a.chunk), '--budget', str(a.budget),
                    '--whole-chunks', a.whole_chunks], cwd=ROOT, check=True, capture_output=True)
    return json.loads((ROOT/'.run/cluster.json').read_text())


def run(a):
    out = ROOT/f'artifacts/phase2-p6/soak-{a.tag}'; out.mkdir(parents=True, exist_ok=True)
    (out/'config.json').write_text(json.dumps(vars(a), indent=1))
    state = start(a); log = (out/'windows.jsonl').open('a')
    end = time.time() + a.hours*3600; w = 0
    try:
        while time.time() < end:
            fault = bool(a.fault_every) and w > 0 and w % a.fault_every == 0
            if fault:
                n = str(1 + (w // a.fault_every) % 3)
                subprocess.run([PY, 'scripts/cluster.py', 'kill', '--worker', n], cwd=ROOT, capture_output=True)
                time.sleep(1)
                subprocess.run([PY, 'scripts/cluster.py', 'restart', '--worker', n], cwd=ROOT, capture_output=True)
                for _ in range(120):  # wait for the restarted worker to load the model
                    if get(f'http://127.0.0.1:{9000+int(n)}/readyz').startswith('ERROR') is False: break
                    time.sleep(1)
                state = json.loads((ROOT/'.run/cluster.json').read_text())
            kind = ['plain', 'plain', 'plain', 'multi-turn'][w % 4]
            length = ['short', 'medium', 'long'][w % 3]
            rows = p1_workloads.make_trace(a.requests, 1000+w, 0.5, length, 'zipf', kind)
            d = out/f'w{w:04d}'; d.mkdir(exist_ok=True)
            (d/'trace.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            p = subprocess.run([PY, 'bench/run.py', '--url', GW, '--trace', str(d/'trace.jsonl'), '--concurrency', '16',
                                '--rate', str(a.rate), '--arrival', 'poisson', '--timeout-ms', '60000', '--warmup', '0',
                                '--state', '.run/cluster.json', '--policy', 'prefix-load', '--backend', 'worker-metal',
                                '--output', str(d/'run')], cwd=ROOT, capture_output=True, text=True)
            s = json.loads((d/'run/summary.json').read_text()) if p.returncode == 0 else {}
            time.sleep(3)  # let in-flight bookkeeping settle before sampling
            rec = dict(window=w, fault=fault, length=length, kind=kind, run_exit=p.returncode,
                       summary={k: s.get(k) for k in ('requests', 'successes', 'failures', 'ttft_p50_ms', 'ttft_p99_ms',
                                                     'tpot_p50_ms', 'output_tokens_per_s', 'interrupted_streams',
                                                     'rejection_rate', 'deadline_misses')},
                       sample=sample(state))
            log.write(json.dumps(rec)+'\n'); log.flush()
            print(w, fault, length, rec['summary'].get('successes'), rec['summary'].get('failures'),
                  rec['summary'].get('ttft_p50_ms'), rec['sample']['thermal'], flush=True)
            w += 1
            time.sleep(a.pause_s)
    finally:
        time.sleep(5)
        final = sample(state); (out/'final.json').write_text(json.dumps(final, indent=1))
        subprocess.run([PY, 'scripts/cluster.py', 'stop'], cwd=ROOT, capture_output=True)
    check(out)


def slope(xs, ys):
    n = len(xs); mx, my = sum(xs)/n, sum(ys)/n
    den = sum((x-mx)**2 for x in xs)
    return sum((x-mx)*(y-my) for x, y in zip(xs, ys))/den if den else 0.0


def check(out):
    out = pathlib.Path(out)
    ws = [json.loads(l) for l in (out/'windows.jsonl').read_text().splitlines() if l.strip()]
    final = json.loads((out/'final.json').read_text())
    res = {}
    res['windows'] = len(ws); res['requests'] = sum((w['summary'].get('requests') or 0) for w in ws)
    res['failures_outside_faults'] = sum((w['summary'].get('failures') or 0) for w in ws if not w['fault'])
    res['failures_in_fault_windows'] = sum((w['summary'].get('failures') or 0) for w in ws if w['fault'])
    res['run_errors'] = sum(w['run_exit'] != 0 for w in ws)
    growth = {}
    body = ws[2:]
    if len(body) >= 3:
        for name in body[0]['sample']['rss_kib']:
            pts = [(w['sample']['t'], w['sample']['rss_kib'].get(name, 0)) for w in body
                   if not w['fault'] and w['sample']['rss_kib'].get(name)]
            if len(pts) >= 3:
                b = slope([p[0] for p in pts], [p[1] for p in pts]); base = pts[0][1]
                growth[name] = b*(pts[-1][0]-pts[0][0])/base if base else None
    res['rss_growth_fraction'] = growth
    g = final.get('gateway', {})
    res['final_gateway_active_queued'] = (g.get('active'), g.get('queued'))
    res['final_workers_active_queued'] = {k: (v.get('active'), v.get('queued')) for k, v in final['workers'].items()}
    # Drift per prompt length (windows rotate short/medium/long): first vs last third of
    # that length's non-fault windows; report the worst length.
    drift = {}
    for length in ('short', 'medium', 'long'):
        t = [w['summary']['ttft_p50_ms'] for w in ws
             if w['length'] == length and not w['fault'] and w['summary'].get('ttft_p50_ms')]
        if len(t) >= 3:
            k = max(1, len(t)//3); first, last = t[:k], t[-k:]
            drift[length] = (sum(last)/len(last))/(sum(first)/len(first)) - 1
    res['ttft_p50_drift_by_length'] = drift
    res['ttft_p50_drift'] = max(drift.values()) if drift else None
    res['thermal_states'] = sorted({w['sample']['thermal'] for w in ws}, key=str)
    ok = (res['failures_outside_faults'] == 0 and res['run_errors'] == 0
          and all(v is not None and v <= 0.10 for v in growth.values())
          and res['final_gateway_active_queued'] == (0.0, 0.0)
          and all(v == (0, 0) for v in res['final_workers_active_queued'].values())
          and (res['ttft_p50_drift'] is None or res['ttft_p50_drift'] <= 0.25))
    res['pass'] = ok
    (out/'check.json').write_text(json.dumps(res, indent=1)); print(json.dumps(res, indent=1))
    return ok


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--hours', type=float, default=2)
    p.add_argument('--rate', type=float, default=6, help='open-loop requests/s per window')
    p.add_argument('--requests', type=int, default=300, help='requests per window')
    p.add_argument('--pause-s', type=float, default=10)
    p.add_argument('--fault-every', type=int, default=0, help='restart one worker every N windows (0 = off)')
    p.add_argument('--chunk', type=int, default=32)
    p.add_argument('--budget', type=int, default=128)
    p.add_argument('--whole-chunks', choices=['on', 'off'], default='off')
    p.add_argument('--tag', default='short')
    p.add_argument('--check', help='only evaluate an existing soak directory')
    a = p.parse_args()
    if a.check: sys.exit(0 if check(a.check) else 1)
    run(a)
