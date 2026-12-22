#!/usr/bin/env python3
"""Multi-GPU scaling test (prepared 2026-12-22; NOT run on rented hardware without approval).

One host with >= 4 NVIDIA GPUs; one worker (or one llama-server) per GPU via
CUDA_VISIBLE_DEVICES. Model: SmolLM2-1.7B-Instruct Q4_K_M (Apache-2.0; same ChatML template
and default system prompt as the 135M model, so the worker accepts it without code changes).

Stages, in order (each refuses to start if the previous one has not passed):
  estimate   print the run matrix, wall time and GPU-hours
  preflight  nvidia-smi, toolchain, download + SHA-256-check the pinned model
  build      CUDA builds of our engine (build-cuda) and pinned upstream llama-server (build-baseline-cuda)
  validate   adapter vs direct llama.cpp on CUDA, same schedule, R = 4: 0 integration failures (hard gate);
             margin change, flips, trajectory changes reported, not gated
  run        the matrix: workers {1,2,4} x load per worker {4,8} x
             {ours: round-robin, least-loaded, prefix-load (one policy at 1 worker); upstream pool}, 3 reps
  summarize  table with TTFT/TPOT/end-to-end p50/p95, tok/s, scaling efficiency vs 1 worker

  python3 bench/scale_cuda.py all            # on the GPU host
  python3 bench/scale_cuda.py all --dry-run  # locally: Metal builds, 135M model, tiny load, labelled not performance

Serving configuration is the default 32/128 (P3 closed on 32/128). ttft-aware routing is
experimental and not part of this matrix.
"""
import argparse, hashlib, json, os, pathlib, shutil, statistics, subprocess, sys, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'bench'))
import p1_workloads  # noqa: E402

PY = sys.executable
MODEL = dict(name='SmolLM2-1.7B-Instruct Q4_K_M', license='Apache-2.0',
             url='https://huggingface.co/HuggingFaceTB/SmolLM2-1.7B-Instruct-GGUF/resolve/'
                 '2d4a76a30b4af41ecd395c35725ac11688d4cfe4/smollm2-1.7b-instruct-q4_k_m.gguf',
             sha256='decd2598bc2c8ed08c19adc3c8fdd461ee19ed5708679d1c54ef54a5a30d4f33', bytes=1055609536,
             path='models/smollm2-1.7b-instruct-q4_k_m.gguf')
POLICIES = ['round-robin', 'least-loaded', 'prefix-load']
EST_RUN_S = 150  # start + load model + 400 requests + stop, per run, on a 4-GPU host (assumed, see estimate)


class Cfg:
    def __init__(self, a):
        self.dry = a.dry_run
        self.out = ROOT/('artifacts/scale-cuda-dryrun' if self.dry else 'artifacts/scale-cuda')
        self.build = ROOT/('build-metal' if self.dry else 'build-cuda')
        self.upstream = ROOT/('build-baseline-metal' if self.dry else 'build-baseline-cuda')
        self.model = ROOT/('models/model.gguf' if self.dry else MODEL['path'])
        self.workers = [1, 2, 4]
        self.per_worker = [2] if self.dry else [4, 8]
        self.reps = 1 if self.dry else a.reps
        self.requests = 16 if self.dry else a.requests
        self.gateway_port, self.worker_port, self.up_port, self.dispatch_port = (8180, 9201, 9301, 8190)
        self.pause_s = 2 if self.dry else 10


def sh(args, env=None, **kw):
    return subprocess.run(args, cwd=ROOT, env={**os.environ, **(env or {})}, **kw)


def cells(c):
    out = []
    for w in c.workers:
        for pw in c.per_worker:
            group = [('ours', p) for p in (['least-loaded'] if w == 1 else POLICIES)] + [('upstream', 'least-loaded')]
            for rep in range(c.reps):
                k = rep % len(group); order = group[k:] + group[:k]  # rotate order per repetition
                out += [dict(workers=w, per_worker=pw, concurrency=w*pw, system=s, policy=p, rep=rep) for s, p in order]
    return out


def name(x):
    return f"w{x['workers']}-c{x['concurrency']}-{x['system']}-{x['policy']}-r{x['rep']}"


def estimate(c):
    n = len(cells(c)); wall_h = (n*EST_RUN_S + 1800 + 900) / 3600  # + build 30 min + preflight/validate 15 min
    print(f'runs: {n} ({len(c.workers)} worker counts x {len(c.per_worker)} loads x systems x {c.reps} reps)')
    print(f'estimated wall time: {wall_h:.1f} h (runs {n*EST_RUN_S/3600:.1f} h at ~{EST_RUN_S}s each, '
          f'build ~0.5 h, preflight + validation ~0.25 h)')
    print(f'GPU-hours on one 4-GPU host (all 4 billed throughout): {4*wall_h:.1f}')
    return n, wall_h


def gpus():
    p = sh(['nvidia-smi', '--query-gpu=index,name,memory.total,driver_version', '--format=csv,noheader'],
           capture_output=True, text=True)
    return [l.strip() for l in p.stdout.splitlines() if l.strip()] if p.returncode == 0 else []


def gpu_snapshot():
    p = sh(['nvidia-smi', '--query-gpu=index,temperature.gpu,clocks.sm,utilization.gpu,memory.used,power.draw',
            '--format=csv,noheader'], capture_output=True, text=True)
    return p.stdout.strip() if p.returncode == 0 else 'nvidia-smi unavailable'


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()


def fingerprint(c):
    return sha256(c.model) + ':smollm-chat-v1'


def preflight(c):
    c.out.mkdir(parents=True, exist_ok=True); rep = {}
    if not c.dry:
        g = gpus(); rep['gpus'] = g
        if len(g) < max(c.workers): sys.exit(f'need {max(c.workers)} GPUs, found {len(g)}: {g}')
        for tool in ('cmake', 'nvcc', 'go', 'curl'):
            if not shutil.which(tool): sys.exit(f'missing tool: {tool}')
        m = ROOT/MODEL['path']
        if not m.exists():
            sh(['curl', '-fL', '-o', str(m), MODEL['url']], check=True)
        if sha256(m) != MODEL['sha256']: sys.exit('model SHA-256 mismatch')
    rep['model'] = str(c.model); rep['model_sha256'] = sha256(c.model)
    (c.out/'preflight.json').write_text(json.dumps(rep, indent=1)); print('preflight ok', rep.get('gpus', 'dry run'))


def build(c):
    if c.dry:
        for b in (c.build/'worker', c.build/'gateway', c.build/'serving_validation', c.upstream/'bin/llama-server'):
            if not b.exists(): sys.exit(f'dry run needs existing local build: {b}')
        print('build: dry run reuses build-metal and build-baseline-metal'); return
    logs = c.out/'build'; logs.mkdir(parents=True, exist_ok=True)
    steps = [
        ['cmake', '-S', 'engine', '-B', str(c.build), '-DCMAKE_BUILD_TYPE=Release', '-DWITH_LLAMA=ON', '-DGGML_CUDA=ON'],
        ['cmake', '--build', str(c.build), '-j'],
        ['cmake', '-S', 'third_party/llama.cpp', '-B', str(c.upstream), '-DCMAKE_BUILD_TYPE=Release', '-DGGML_CUDA=ON',
         '-DLLAMA_BUILD_SERVER=ON', '-DLLAMA_BUILD_TESTS=OFF', '-DLLAMA_BUILD_EXAMPLES=OFF'],
        ['cmake', '--build', str(c.upstream), '--target', 'llama-server', '-j'],
        ['go', '-C', 'gateway', 'build', '-o', str(c.build/'gateway'), './cmd/gateway'],
    ]
    for i, s in enumerate(steps):
        with open(logs/f'step{i}.log', 'w') as f:
            if sh(s, stdout=f, stderr=subprocess.STDOUT).returncode: sys.exit(f'build step failed: {s} (see {f.name})')
    print('build ok')


RETAINED = 4  # retained prompts per worker; R = 8 not accepted (docs/RETAINED_PROMPTS.md)


def validate(c):
    """GPU correctness rule (fixed 2026-12-22, docs/ROUTING_WORKLOAD_PLAN.md):
    HARD GATE: adapter vs direct llama.cpp, same schedule, same R: 0 integration failures
    (and at least one comparison). REPORTED, NOT GATED: per-scenario margin change,
    next-token flips, trajectory changes, strict failures. The Metal/135M limit 0.018982
    does not transfer to CUDA/1.7B. No Metal limit or past result changes."""
    import p3_numeric
    d = c.out/'validate'; d.mkdir(parents=True, exist_ok=True)
    with open(d/'results.jsonl', 'w') as f, open(d/'stderr.log', 'w') as e:
        rc = sh([str(c.build/'serving_validation'), str(c.model), 'tests/fixtures/p02-heldout.json', '99',
                 '0', '32', '128', '0', str(RETAINED)],
                env={'CUDA_VISIBLE_DEVICES': '0'}, stdout=f, stderr=e).returncode
    summ = [json.loads(l) for l in (d/'results.jsonl').read_text().splitlines() if '"summary"' in l]
    if not summ: sys.exit(f'validation produced no summary (exit {rc}); see {d}/stderr.log')
    s = summ[-1]; s['exit'] = rc; s['retained'] = RETAINED
    per = p3_numeric.summarize(d/'results.jsonl')['scenarios']
    s['reported_not_gated'] = {sc: {k: v[k] for k in ('max_abs', 'max_margin_delta', 'next_token_flips',
                                                       'trajectory_changes', 'strict_failures', 'min_top5_overlap')}
                               for sc, v in per.items()}
    (d/'summary.json').write_text(json.dumps(s, indent=1))
    print('validate:', json.dumps({k: s[k] for k in ('integration_comparisons', 'integration_failures', 'retained', 'exit')}))
    for sc, v in s['reported_not_gated'].items(): print('  reported, not gated:', sc, json.dumps(v))
    if s.get('integration_comparisons', 0) < 1 or s['integration_failures'] != 0:
        sys.exit('STOP: adapter-vs-direct integration failures (or no comparisons) on this backend; do not run the matrix')
    print('validate ok: 0 integration failures (margin/flips/trajectories reported, not gating)')


def wait(url, timeout=300):
    end = time.time()+timeout
    while time.time() < end:
        try:
            if urllib.request.urlopen(url, timeout=1).status == 200: return True
        except Exception:  # noqa: BLE001
            time.sleep(.5)
    return False


def start(c, x, d):
    procs, fp, urls = [], fingerprint(c), []
    logs = d/'logs'; logs.mkdir(parents=True, exist_ok=True)
    for i in range(x['workers']):
        env = {'CUDA_VISIBLE_DEVICES': str(i)}
        if x['system'] == 'ours':
            port = c.worker_port+i
            cmd = [str(c.build/'worker'), '--backend', 'llama', '--model', str(c.model), '--fingerprint', fp,
                   '--port', str(port), '--slots', '8', '--context', '2048', '--budget', '128', '--chunk', '32',
                   '--gpu-layers', '99']
            ready = f'http://127.0.0.1:{port}/readyz'
        else:
            port = c.up_port+i
            cmd = [str(c.upstream/'bin/llama-server'), '-m', str(c.model), '--host', '127.0.0.1', '--port', str(port),
                   '--alias', 'cluster-model', '-np', '8', '-c', str(8*2048), '--kv-unified', '--kv-unified-per-slot',
                   '2048', '-b', '128', '-ub', '128', '-t', '4', '-tb', '4', '-ngl', '99', '--cache-ram', '0',
                   '--no-context-shift']
            ready = f'http://127.0.0.1:{port}/health'
        f = open(logs/f'{x["system"]}{i}.log', 'w')
        procs.append(dict(name=f'{x["system"]}{i}', proc=subprocess.Popen(cmd, cwd=ROOT, env={**os.environ, **env},
                                                                        stdout=f, stderr=subprocess.STDOUT), argv=cmd, env=env))
        urls.append((f'http://127.0.0.1:{port}', ready))
    for u, r in urls:
        if not wait(r): raise RuntimeError(f'not ready: {r}')
    if x['system'] == 'ours':
        cmd = [str(c.build/'gateway'), '-listen', f'127.0.0.1:{c.gateway_port}', '-workers', ','.join(u for u, _ in urls),
               '-policy', x['policy'], '-fingerprint', fp, '-serving-config', 'c32-b128-w0', '-worker-slots', '8']
        front = f'http://127.0.0.1:{c.gateway_port}'; ready = front+'/readyz'
    else:
        cmd = [PY, 'bench/dispatch.py', '--urls', ','.join(u for u, _ in urls), '--policy', x['policy'],
               '--listen', f'127.0.0.1:{c.dispatch_port}', '--log', str(d/'dispatch.jsonl')]
        front = f'http://127.0.0.1:{c.dispatch_port}'; ready = front+'/health'
    f = open(logs/'front.log', 'w')
    procs.append(dict(name='front', proc=subprocess.Popen(cmd, cwd=ROOT, stdout=f, stderr=subprocess.STDOUT), argv=cmd, env={}))
    if not wait(ready, 60): raise RuntimeError(f'front not ready: {ready}')
    state = dict(processes=[dict(name=p['name'], pid=p['proc'].pid, args=p['argv'], env=p['env']) for p in procs])
    (d/'state.json').write_text(json.dumps(state, indent=1))
    return front, procs


def stop(procs):
    for p in reversed(procs):
        p['proc'].terminate()
    for p in procs:
        try: p['proc'].wait(timeout=15)
        except subprocess.TimeoutExpired: p['proc'].kill()


def pct(xs, q):
    xs = sorted(xs); return xs[min(len(xs)-1, int(q*len(xs)))] if xs else None


def run(c, resume):
    if not (c.out/'validate/summary.json').exists() or json.loads((c.out/'validate/summary.json').read_text())['integration_failures']:
        sys.exit('run refused: validate has not passed')
    log = c.out/'runs.jsonl'
    done = {json.loads(l)['name'] for l in log.read_text().splitlines() if '"ok"' in l} if resume and log.exists() else set()
    with log.open('a') as L:
        for x in cells(c):
            n = name(x)
            if n in done: continue
            d = c.out/'runs'/n; d.mkdir(parents=True, exist_ok=True)
            rows = p1_workloads.make_trace(c.requests, 700+x['rep'], 0.7, 'medium', 'zipf', 'plain', tenants=16)  # stays under the per-tenant limit of 8
            (d/'trace.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
            rec = dict(name=n, **x, gpu_before=None if c.dry else gpu_snapshot())
            try:
                front, procs = start(c, x, d)
            except Exception as e:  # noqa: BLE001
                rec.update(status=f'start_failed: {e}'); L.write(json.dumps(rec)+'\n'); L.flush(); print(n, rec['status']); continue
            try:
                args = [PY, 'bench/run.py', '--url', front, '--trace', str(d/'trace.jsonl'), '--concurrency', str(x['concurrency']),
                        '--timeout-ms', '120000', '--warmup', '0', '--state', str((d/'state.json').relative_to(ROOT)),
                        '--policy', f"{x['system']}-{x['policy']}", '--backend', 'upstream-cuda' if x['system'] == 'upstream' else 'worker-cuda',
                        '--output', str(d/'run')]
                if x['system'] == 'upstream': args.append('--llama-server')
                p = sh(args, capture_output=True, text=True)
                if p.returncode:
                    (d/'run-stderr.txt').write_text(p.stderr); rec['status'] = f'run_failed:{p.returncode}'
                else:
                    rs = [json.loads(l) for l in (d/'run/requests.jsonl').read_text().splitlines() if l.strip()]
                    ok = [r for r in rs if r.get('success')]; s = json.loads((d/'run/summary.json').read_text())
                    get = lambda k: [r[k] for r in ok if r.get(k) is not None]
                    rec.update(status='ok', requests=len(rs), successes=len(ok),
                               ttft_p50=pct(get('ttft_ms'), .5), ttft_p95=pct(get('ttft_ms'), .95),
                               tpot_p50=pct(get('tpot_ms'), .5), tpot_p95=pct(get('tpot_ms'), .95),
                               e2e_p50=pct(get('latency_ms'), .5), e2e_p95=pct(get('latency_ms'), .95),
                               output_tok_s=s.get('output_tokens_per_s'), cache_hit_token_ratio=s.get('cache_hit_token_ratio'))
            finally:
                stop(procs); rec['gpu_after'] = None if c.dry else gpu_snapshot()
            L.write(json.dumps(rec)+'\n'); L.flush()
            print(n, rec['status'], rec.get('ttft_p50'), rec.get('tpot_p50'), rec.get('output_tok_s'), flush=True)
            time.sleep(c.pause_s)


def summarize(c):
    log = c.out/'runs.jsonl'
    rs = [json.loads(l) for l in log.read_text().splitlines() if l.strip()] if log.exists() else []
    last = {r['name']: r for r in rs if r.get('status') == 'ok'}
    groups = {}
    for r in last.values(): groups.setdefault((r['per_worker'], r['system'], r['policy'], r['workers']), []).append(r)
    med = lambda g, k: statistics.median(x[k] for x in g if x.get(k) is not None)
    lines = ['| req/worker | system | policy | workers | conc. | n | TTFT p50 | TTFT p95 | TPOT p50 | TPOT p95 | E2E p50 | E2E p95 | tok/s | scaling eff. |',
             '|---|---|---|---|---|---|---|---|---|---|---|---|---|---|']
    base = {}
    for k in sorted(groups):
        g = groups[k]; tok = med(g, 'output_tok_s')
        if k[3] == 1: base[(k[0], k[1])] = tok
        b = base.get((k[0], k[1])); eff = f'{tok/(b*k[3]):.2f}' if b else '—'
        lines.append(f"| {k[0]} | {k[1]} | {k[2]} | {k[3]} | {k[0]*k[3]} | {len(g)} | {med(g,'ttft_p50'):.1f} | {med(g,'ttft_p95'):.1f} | "
                     f"{med(g,'tpot_p50'):.2f} | {med(g,'tpot_p95'):.2f} | {med(g,'e2e_p50'):.0f} | {med(g,'e2e_p95'):.0f} | {tok:.0f} | {eff} |")
    note = ('\n\nDRY RUN on one Mac (Metal, 135M model, all "GPUs" shared): functional check only, not performance.\n'
            if c.dry else '\n\nScaling efficiency = tok/s / (1-worker tok/s of the same system x workers).\n')
    (c.out/'summary.md').write_text('\n'.join(lines)+note); print('\n'.join(lines)+note)


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('stage', choices=['estimate', 'preflight', 'build', 'validate', 'run', 'summarize', 'all'])
    p.add_argument('--dry-run', action='store_true')
    p.add_argument('--reps', type=int, default=3)
    p.add_argument('--requests', type=int, default=400)
    p.add_argument('--resume', action='store_true')
    a = p.parse_args(); c = Cfg(a)
    stages = ['estimate', 'preflight', 'build', 'validate', 'run', 'summarize'] if a.stage == 'all' else [a.stage]
    for s in stages:
        print(f'== {s}', flush=True)
        {'estimate': estimate, 'preflight': preflight, 'build': build, 'validate': validate,
         'run': lambda c: run(c, a.resume), 'summarize': summarize}[s](c)
