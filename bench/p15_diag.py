#!/usr/bin/env python3
"""P1.5 worker-efficiency diagnosis (measurement only; nothing here is adopted).

Concurrency-1 requests with unique (uncacheable) prompts at several lengths, across
configurations that isolate the gateway hop, the worker loop's 1 ms sleep, the
per-step status rebuild, and prefill chunk size (diagnostic only: chunk changes
are numerical changes and are NOT adopted). Upstream llama-server is the reference.
Fits TTFT = a + b*prompt_tokens and reports TPOT per configuration.
"""
import json, os, pathlib, random, statistics, subprocess, sys, time, urllib.request

ROOT = pathlib.Path(__file__).resolve().parents[1]
OUT = ROOT/'artifacts/phase2-p15'
PY = sys.executable
LENGTHS = [8, 32, 64, 128, 256, 512]  # words; ~3 tokens each, stays under 2,048 context
N = int(os.environ.get('P15_N', 10))
GW, W1, UP = 'http://127.0.0.1:8080', 'http://127.0.0.1:9001', 'http://127.0.0.1:9101'
CONFIGS = [  # name, start kind, request mode, chunk, env
    ('gw-chunk32', 'ours', 'gateway', 32, {}),
    ('direct-chunk32', 'ours', 'direct', 32, {}),
    ('gw-chunk32-nosleep', 'ours', 'gateway', 32, {'DIAG_SLEEP_US': '0'}),
    ('gw-chunk32-update100ms', 'ours', 'gateway', 32, {'DIAG_UPDATE_MS': '100'}),
    ('gw-chunk32-nosleep-update100ms', 'ours', 'gateway', 32, {'DIAG_SLEEP_US': '0', 'DIAG_UPDATE_MS': '100'}),
    ('gw-chunk128', 'ours', 'gateway', 128, {}),
    ('gw-chunk128-nosleep-update100ms', 'ours', 'gateway', 128, {'DIAG_SLEEP_US': '0', 'DIAG_UPDATE_MS': '100'}),
    ('upstream-one', 'upstream', 'upstream', None, {}),
]


VOCAB = ('the river city wind rain light house road field stone market winter garden morning '
         'water forest people music paper window train bridge mountain school story letter').split()


def prompt(n_words, rng):
    # Leading random id makes every prompt unique right after the shared system prompt,
    # so no cached prefix beyond it; common words keep ~1 token per word.
    words = [rng.choice(VOCAB) for _ in range(n_words)]
    return f'Record {rng.getrandbits(40)}: ' + ' '.join(words) + ' Summarize.'


def post(url, body, stream):
    req = urllib.request.Request(url, json.dumps(body).encode(), {'Content-Type': 'application/json', 'X-Tenant-ID': f't{random.getrandbits(32)}'})
    return urllib.request.urlopen(req, timeout=120)


def sse_times(resp, worker_format):
    t0 = time.perf_counter(); first = last = None; n = 0; prompt_tokens = None
    for line in resp:
        if not line.startswith(b'data: '): continue
        raw = line[6:].strip()
        if raw == b'[DONE]': break
        v = json.loads(raw)
        if worker_format:
            if v.get('type') == 'token': tok = True
            elif v.get('type') == 'done': prompt_tokens = v.get('prompt_tokens'); break
            else: tok = False
        else:
            if v.get('usage'): prompt_tokens = v['usage'].get('prompt_tokens')
            ch = v.get('choices') or [{}]; tok = bool(ch[0].get('delta', {}).get('content'))
        if tok:
            now = time.perf_counter(); n += 1; first = first or now; last = now
    return first, last, n, prompt_tokens


def one(mode, text, fingerprint):
    msgs = [{'role': 'user', 'content': text}]
    start = time.perf_counter()
    if mode == 'direct':
        toks = json.loads(post(W1+'/tokenize', {'messages': msgs}, False).read())['tokens']
        start = time.perf_counter()  # exclude tokenization: gateway path includes it, reported separately
        body = dict(request_id=f'd{random.getrandbits(40)}', attempt=0, fingerprint=fingerprint, tenant='diag',
                    tokens=toks, max_tokens=32, timeout_ms=60000)
        r = post(W1+'/generate', body, True); first, last, n, pt = sse_times(r, True)
    else:
        url = GW if mode == 'gateway' else UP
        body = dict(model='cluster-model', messages=msgs, max_tokens=32, temperature=0, stream=True)
        if mode == 'upstream': body['stream_options'] = {'include_usage': True}
        r = post(url+'/v1/chat/completions', body, True); first, last, n, pt = sse_times(r, False)
    if first is None: return None
    return dict(ttft_ms=(first-start)*1000, tpot_ms=(last-first)*1000/(n-1) if n > 1 else None, tokens=n, prompt_tokens=pt)


def fit(rows):
    xs = [r['prompt_tokens'] for r in rows]; ys = [r['ttft_ms'] for r in rows]
    mx, my = statistics.mean(xs), statistics.mean(ys)
    b = sum((x-mx)*(y-my) for x, y in zip(xs, ys))/sum((x-mx)**2 for x in xs)
    return my-b*mx, b


def run(cfg):
    name, kind, mode, chunk, env = cfg
    e = dict(os.environ, **env)
    if kind == 'ours':
        subprocess.run([PY, 'scripts/cluster.py', 'start', '--build', 'build-diag', '--backend', 'llama', '--workers', '1',
                        '--gpu-layers', '99', '--chunk', str(chunk)], cwd=ROOT, env=e, check=True, capture_output=True)
        fp = json.loads(urllib.request.urlopen(W1+'/healthz').read())['fingerprint']
    else:
        subprocess.run([PY, 'bench/upstream_pool.py', 'start', '--servers', '1', '--allow-invalid-host'], cwd=ROOT, check=True, capture_output=True)
        fp = None
    rng = random.Random(7); rows = []
    try:
        for _ in range(3): one(mode, prompt(32, rng), fp)  # warm-up (unique prompts)
        for L in LENGTHS:
            for _ in range(N):
                r = one(mode, prompt(L, rng), fp)
                if r: rows.append(dict(r, words=L))
    finally:
        if kind == 'ours':
            diag = [json.loads(l) for l in (ROOT/'.run/worker1.log').read_text().splitlines() if '"diag"' in l]
            subprocess.run([PY, 'scripts/cluster.py', 'stop'], cwd=ROOT, capture_output=True)
        else:
            diag = []; subprocess.run([PY, 'bench/upstream_pool.py', 'stop'], cwd=ROOT)
        time.sleep(2)
    a, b = fit(rows)
    res = dict(config=name, requests=len(rows), ttft_intercept_ms=a, ttft_ms_per_token=b,
               tpot_p50_ms=statistics.median([r['tpot_ms'] for r in rows if r['tpot_ms']]),
               ttft_p50_by_words={L: statistics.median([r['ttft_ms'] for r in rows if r['words'] == L]) for L in LENGTHS},
               prompt_tokens_by_words={L: statistics.median([r['prompt_tokens'] or 0 for r in rows if r['words'] == L]) for L in LENGTHS},
               worker_loop=dict(busy_loop_us=statistics.median([d['busy_loop_us'] for d in diag]),
                                update_us=statistics.median([d['update_us'] for d in diag]),
                                sleep_us=statistics.median([d['sleep_us'] for d in diag])) if diag else None)
    (OUT/f'{name}.json').write_text(json.dumps(dict(result=res, rows=rows), indent=2))
    return res


if __name__ == '__main__':
    OUT.mkdir(parents=True, exist_ok=True)
    only = sys.argv[1:]
    results = [run(c) for c in CONFIGS if not only or c[0] in only]
    (OUT/'summary.json').write_text(json.dumps(results, indent=2))
    print(f"{'config':34} {'TTFT a(ms)':>10} {'ms/tok':>7} {'TPOT':>6} {'TTFT@128w':>9} {'TTFT@512w':>10} {'loop us':>8} {'update us':>9}")
    for r in results:
        wl = r['worker_loop'] or {}
        print(f"{r['config']:34} {r['ttft_intercept_ms']:10.1f} {r['ttft_ms_per_token']:7.3f} {r['tpot_p50_ms']:6.2f} "
              f"{r['ttft_p50_by_words'][128]:9.1f} {r['ttft_p50_by_words'][512]:10.1f} {wl.get('busy_loop_us', float('nan')):8.0f} {wl.get('update_us', float('nan')):9.0f}")
