#!/usr/bin/env python3
"""Execute a P1 stage plan cell by cell (p1_workloads.plan).

Each cell: host gate -> start target -> optional unmeasured warm pass -> measured
bench/run.py -> stop target -> record. A cell whose pre-run host gate fails is
recorded as skipped (not run) unless --allow-invalid-host, in which case results
are labeled invalid. Results: <out>/<stage>/r<repeat>-c<cell>-<target>-<cache>/.
"""
import argparse, json, pathlib, subprocess, sys, time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'bench'))
import p1_host, p1_workloads  # noqa: E402

PY = sys.executable
OURS = {'sequential': ('prefix-load', 1), 'ours-one': ('prefix-load', 1), 'round-robin': ('round-robin', 3),
        'least-loaded': ('least-loaded', 3), 'prefix-only': ('prefix-only', 3), 'prefix-load': ('prefix-load', 3)}
UPSTREAM = {'upstream-one': 1, 'upstream-three': 3}
GATEWAY, DISPATCH = 'http://127.0.0.1:8080', 'http://127.0.0.1:8090'


def sh(args, **kw):
    return subprocess.run(args, cwd=ROOT, **kw)


def start(cell, out):
    t = cell['target']
    if t in OURS:
        policy, workers = OURS[t]
        sh([PY, 'scripts/cluster.py', 'start', '--build', 'build-metal', '--backend', 'llama', '--workers', str(workers),
            '--gpu-layers', '99', '--policy', policy], check=True, capture_output=True)
        return GATEWAY, '.run/cluster.json', workers, None
    n = UPSTREAM[t]
    sh([PY, 'bench/upstream_pool.py', 'start', '--servers', str(n), '--allow-invalid-host'], check=True, capture_output=True)
    urls = json.loads((ROOT/'bench/results/upstream-pool.json').read_text())['urls']
    d = subprocess.Popen([PY, 'bench/dispatch.py', '--urls', ','.join(urls), '--policy', 'least-loaded',
                          '--log', str(out/'dispatch.jsonl')], cwd=ROOT)
    for _ in range(50):
        if sh(['curl', '-sf', DISPATCH+'/health'], capture_output=True).returncode == 0: break
        time.sleep(.1)
    return DISPATCH, 'bench/results/upstream-pool.json', n, d


def stop(cell, dispatcher):
    if dispatcher:
        dispatcher.terminate(); dispatcher.wait(timeout=10)
        sh([PY, 'bench/upstream_pool.py', 'stop'])
    else:
        sh([PY, 'scripts/cluster.py', 'stop'], capture_output=True)
    time.sleep(2)


def run_cell(cell, a, base):
    name = f"r{cell['repeat']}-c{cell['cell']}-{cell['target']}-{cell['cache']}"
    out = base/name; out.mkdir(parents=True, exist_ok=True)
    workers = 3 if cell['target'] in ('upstream-three',) or OURS.get(cell['target'], (0, 1))[1] == 3 else 1
    attempts = []
    for attempt in range(a.gate_retries+1):  # transient spikes: wait and re-check; thresholds unchanged
        pre = p1_host.snapshot(); reasons = p1_host.invalid_reasons(pre, workers=workers)
        attempts.append(dict(reasons=reasons, top_background=[(x['command'][-60:], x['cpu_pct']) for x in pre['top_background'][:3]]))
        if not reasons or attempt == a.gate_retries: break
        if 'insufficient free+inactive memory estimate' in reasons and a.auto_purge:
            # Needs a NOPASSWD sudoers rule for /usr/sbin/purge; -n never prompts.
            attempts[-1]['purge_exit'] = sh(['sudo', '-n', '/usr/sbin/purge'], capture_output=True).returncode
        time.sleep(a.gate_wait_s)
    record = dict(cell=cell, name=name, host_invalid_before=reasons, gate_attempts=attempts)
    if reasons and not a.allow_invalid_host:
        record['status'] = 'skipped_host_invalid'; return record
    trace = out/'trace.jsonl'
    rows = p1_workloads.make_trace(a.requests, cell['seed'], cell['overlap'], cell['length'], cell['popularity'],
                                   cell['kind'] if cell['kind'] != 'plain' else 'plain')
    trace.write_text(''.join(json.dumps(r)+'\n' for r in rows))
    url, state, n, dispatcher = start(cell, out)
    try:
        common = [PY, 'bench/run.py', '--url', url, '--trace', str(trace), '--concurrency', str(cell['concurrency']),
                  '--timeout-ms', str(a.timeout_ms), '--warmup', '0', '--state', state, '--policy', cell['target'],
                  '--backend', 'upstream-metal' if dispatcher else 'worker-metal']
        if dispatcher: common.append('--llama-server')
        if cell['cache'] == 'warm':  # unmeasured pass over the same trace
            sh(common+['--output', str(out/'warm-pass')], check=True, capture_output=True)
        measured = common+['--output', str(out/'run'), '--host-gate', '--host-workers', str(n)]
        if cell['rate']: measured += ['--rate', str(cell['rate']), '--arrival', cell['arrival']]
        p = sh(measured, capture_output=True, text=True)
        record['status'] = 'ok' if p.returncode == 0 else f'run_failed:{p.returncode}'
        if p.returncode: (out/'run-stderr.txt').write_text(p.stderr)
        else:
            s = json.loads((out/'run/summary.json').read_text())
            record.update(host_valid=s.get('host_valid') and not reasons,
                          summary={k: s.get(k) for k in ('requests', 'successes', 'failures', 'ttft_p50_ms', 'ttft_p99_ms',
                                                        'tpot_p50_ms', 'output_tokens_per_s', 'goodput_requests_per_s')})
    finally:
        stop(cell, dispatcher)
    return record


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['pilot', 'primary', 'crossover', 'load', 'workloads'])
    p.add_argument('--requests', type=int, default=200, help='per run; 5 repeats x 200 = 1,000 per primary cell')
    p.add_argument('--repetitions', type=int, default=5)
    p.add_argument('--timeout-ms', type=int, default=60000)
    p.add_argument('--output', default='artifacts/phase2-p1/runs')
    p.add_argument('--allow-invalid-host', action='store_true')
    p.add_argument('--gate-retries', type=int, default=3)
    p.add_argument('--resume', action='store_true', help='skip cells already recorded ok on a valid host in cells.jsonl')
    p.add_argument('--gate-wait-s', type=float, default=20)
    p.add_argument('--auto-purge', action='store_true', help='run sudo -n purge when the memory gate fails')
    p.add_argument('--stop-after-skips', type=int, default=3, help='abort after this many consecutive host-invalid skips')
    p.add_argument('--allow-fewer-repetitions', action='store_true', help='permit <5 repetitions (reported as a deviation)')
    p.add_argument('--cooldown-s', type=float, default=0, help='idle pause before each cell, to let the fanless host cool')
    p.add_argument('--only', default='', help='comma-separated cell names to run, in this order (gap filling)')
    a = p.parse_args()
    base = ROOT/a.output/a.stage; base.mkdir(parents=True, exist_ok=True)
    done = set()
    if a.resume and (base/'cells.jsonl').exists():
        done = {json.loads(l)['name'] for l in (base/'cells.jsonl').read_text().splitlines() if l.strip() and json.loads(l)['status'] == 'ok' and json.loads(l).get('host_valid')}
    log = (base/'cells.jsonl').open('a'); skips = 0
    cells = p1_workloads.plan(a.stage, a.repetitions, a.allow_fewer_repetitions)
    key = lambda c: f"r{c['repeat']}-c{c['cell']}-{c['target']}-{c['cache']}"
    if a.only:
        want = a.only.split(','); by = {key(c): c for c in cells}
        cells = [by[n] for n in want if n in by]
    for cell in cells:
        if f"r{cell['repeat']}-c{cell['cell']}-{cell['target']}-{cell['cache']}" in done: continue
        if a.cooldown_s: time.sleep(a.cooldown_s)
        r = run_cell(cell, a, base); log.write(json.dumps(r)+'\n'); log.flush()
        print(r['name'], r['status'], r.get('summary', r.get('host_invalid_before')), flush=True)
        skips = skips+1 if r['status'] == 'skipped_host_invalid' else 0
        if skips >= a.stop_after_skips:
            print('aborting: host gate failing repeatedly'); sys.exit(3)
