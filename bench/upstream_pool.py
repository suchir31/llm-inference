#!/usr/bin/env python3
"""Matched upstream llama-server pool for P1 (Metal envelope from the serving contract).

Each server mirrors one worker: 8 slots x 2,048 tokens unified KV, batch/ubatch 128,
4 threads, GPU layers 99. Upstream RAM prompt cache is disabled and native slot
prompt reuse stays enabled (both recorded in the manifest). Chunk-32 prefill has no
upstream equivalent; that mismatch is recorded, not hidden.
"""
import argparse, json, os, pathlib, signal, subprocess, sys, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
STATE = ROOT/'bench/results/upstream-pool.json'
UNMATCHED = ['worker prefill chunk 32 has no upstream equivalent (upstream uses -b/-ub only)',
             'upstream slot prompt reuse differs from worker saved-prefix slots and eviction',
             'upstream scheduling and KV ownership are native llama-server, not the worker scheduler']


def argv(a, port):
    return [str(ROOT/a.build/'bin/llama-server'), '-m', str(ROOT/'models/model.gguf'), '--host', '127.0.0.1',
            '--port', str(port), '--alias', 'cluster-model', '-np', str(a.slots), '-c', str(a.slots*a.context),
            '--kv-unified', '--kv-unified-per-slot', str(a.context), '-b', str(a.batch), '-ub', str(a.batch),
            '-t', str(a.threads), '-tb', str(a.threads), '-ngl', str(a.gpu_layers), '--cache-ram', '0',
            '--no-context-shift']


def healthy(url):
    try:
        with urllib.request.urlopen(url+'/health', timeout=1) as r:
            return r.status == 200
    except Exception:
        return False


def stop():
    if not STATE.exists():
        return
    for pid in json.loads(STATE.read_text())['pids']:
        try: os.kill(pid, signal.SIGTERM)
        except ProcessLookupError: pass
    STATE.unlink()


def start(a):
    if STATE.exists(): sys.exit('pool already running; stop it first')
    sys.path.insert(0, str(ROOT/'bench')); import p1_host
    before = p1_host.snapshot()
    reasons = p1_host.invalid_reasons(before, workers=a.servers)
    if reasons and not a.allow_invalid_host:
        sys.exit('host gate failed: '+'; '.join(reasons))
    STATE.parent.mkdir(parents=True, exist_ok=True)
    procs, urls, cmds = [], [], []
    for i in range(a.servers):
        port = a.base_port+i; cmd = argv(a, port)
        log = (STATE.parent/f'upstream-{i+1}.log').open('w')
        procs.append(subprocess.Popen(cmd, cwd=ROOT, stdout=log, stderr=log)); urls.append(f'http://127.0.0.1:{port}'); cmds.append(cmd)
    STATE.write_text(json.dumps(dict(pids=[p.pid for p in procs]), indent=2))
    deadline = time.time()+a.startup_s
    while not all(healthy(u) for u in urls):
        if time.time() > deadline or any(p.poll() is not None for p in procs):
            stop(); sys.exit('upstream startup failed; see bench/results/upstream-*.log')
        time.sleep(.2)
    after = p1_host.snapshot([p.pid for p in procs])
    manifest = dict(urls=urls, pids=[p.pid for p in procs], argv=cmds, unmatched=UNMATCHED,
                    host_valid=not reasons, host_invalid_reasons=reasons,
                    host_invalid_after_start=p1_host.invalid_reasons(after, before, a.servers),
                    owned_rss_kib=after['owned_rss_kib'],
                    build_flags=subprocess.run(['cmake', '-LA', '-N', a.build], cwd=ROOT, capture_output=True, text=True).stdout)
    STATE.write_text(json.dumps(manifest, indent=2))
    print(json.dumps({k: manifest[k] for k in ('urls', 'host_valid', 'host_invalid_after_start', 'owned_rss_kib')}, indent=2))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('action', choices=['start', 'stop'])
    p.add_argument('--servers', type=int, choices=[1, 3], default=1)
    p.add_argument('--build', default='build-baseline-metal')
    p.add_argument('--base-port', type=int, default=9101)
    p.add_argument('--slots', type=int, default=8)
    p.add_argument('--context', type=int, default=2048)
    p.add_argument('--batch', type=int, default=128)
    p.add_argument('--threads', type=int, default=4)
    p.add_argument('--gpu-layers', type=int, default=99)
    p.add_argument('--startup-s', type=float, default=120)
    p.add_argument('--allow-invalid-host', action='store_true', help='functional checks only; manifest is labeled invalid')
    a = p.parse_args()
    stop() if a.action == 'stop' else start(a)
